// Prefix scores for stored, zero-based uint16 hard labels (up to 1,000 classes).
// The driver validates ranges and shapes before entering this native routine.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <intrin.h>
#define API __declspec(dllexport)
#if defined(_M_X64)
#define popcount __popcnt64
#else
inline int popcount(std::uint64_t value) {
    int n = 0;
    for (; value; value &= value - 1)
        ++n;
    return n;
}
#endif
#else
#define API
#define popcount __builtin_popcountll
#endif
using u8 = std::uint8_t;
using Label = std::uint16_t;
using u64 = std::uint64_t;

namespace {
// Each bank contains R blocks of J origins at D depths. B nested query
// budgets end at Q. Method and candidate indices match the Python wrapper.
constexpr int Q = 1024, B = 7, J = 17, D = 4, H = J * D, R = 64, M = 13;
using Scores = double[B][M][J];
inline double safe(double a, double b) { return b > 0 ? a / b : 0.; }

struct Trace {
    u64 bits[Q / 64] = {};
    int hits[B] = {};
    void build(const Label *src, const Label *truth) {
        int n = 0, b = 0;
        for (int t = 0; t < Q; t++) {
            if (src[t] == truth[t]) {
                n++;
                bits[t >> 6] |= 1ull << (t & 63);
            }
            if (t + 1 == (16 << b))
                hits[b++] = n;
        }
    }
};
struct Entropy {
    double l[Q + 1], h[B][Q + 1];
    Entropy() {
        l[0] = 0;
        for (int i = 1; i <= Q; i++)
            l[i] = i * std::log(double(i));
        for (int k = 0; k < B; k++) {
            int q = 16 << k;
            for (int i = 0; i <= q; i++)
                h[k][i] = l[q] - (l[i] + l[q - i]);
        }
    }
    // Group symmetric terms so swapping the two traces gives the same score.
    double mi(int k, int a, int b, int both) const {
        int q = 16 << k;
        if (a == 0 || b == 0 || a == q || b == q)
            return 0;
        double joint = l[q] - ((l[both] + l[q - a - b + both]) + (l[a - both] + l[b - both]));
        double m = h[k][a], n = h[k][b];
        return ((m + n) - joint) / std::min(m, n);
    }
};

void families(Scores &scores, const Entropy &tab, const Trace *bank, const Trace &y) {
    for (int j = 0; j < J; j++) {
        double best[B] = {};
        for (int r = j * R * D; r < (j + 1) * R * D; r++) {
            const Trace &x = bank[r];
            u64 a = x.bits[0] & y.bits[0];
            int n = 0;
            for (int k = 0; k < B; k++) {
                if (k == 0)
                    n = int(popcount(a & 65535ull));
                if (k == 1)
                    n = int(popcount(a & 4294967295ull));
                if (k == 2)
                    n = int(popcount(a));
                if (k >= 3)
                    for (int w = 1 << (k - 3); w < (1 << (k - 2)); w++)
                        n += int(popcount(x.bits[w] & y.bits[w]));
                best[k] = std::max(best[k], tab.mi(k, x.hits[k], y.hits[k], n));
            }
        }
        for (int k = 0; k < B; k++)
            scores[k][12][j] = best[k];
    }
}

// The joint histogram lives on the heap once per worker. Empty only observed
// cells after each pair. No quadratic scan or dense centered matrix per prefix.
void compare(Scores &scores, int j, int C, const Label *p, const Label *y, const Label *truth,
             Label *xy, const Entropy &tab) {
    int px[1000] = {}, py[1000] = {};
    int same = 0, hit = 0, n11 = 0, n10 = 0, n01 = 0, n00 = 0;
    int sp = 0, sy = 0, sxy = 0, dot = 0;
    long long u3 = 0, v3 = 0;
    for (int t = 0, k = 0; t < Q; t++) {
        int a = p[t], f = y[t], u = a == truth[t], v = f == truth[t];
        same += a == f;
        hit += (a == f && !u);
        n11 += u * v;
        n10 += u * (1 - v);
        n01 += v * (1 - u);
        n00 += (1 - u) * (1 - v);
        dot += py[a] + px[f] + (a == f);
        u3 += 3LL * px[a] * (px[a] + 1) + 1;
        v3 += 3LL * py[f] * (py[f] + 1) + 1;
        sp += 2 * (px[a]++) + 1;
        sy += 2 * (py[f]++) + 1;
        sxy += 2 * (xy[a * C + f]++) + 1;
        int q = t + 1;
        if (q != (16 << k))
            continue;
        auto s = scores[k++];
        int m = n11 + n10, n = n11 + n01;
        long long qq = 1LL * q * q;
        // Direct agreement, shared wrong labels and differences of pairwise
        // label-equality matrices, expressed via marginal and joint counts.
        s[0][j] = double(same) / q;
        s[1][j] = safe(hit, q - m);
        s[2][j] = -double(sp + sy - 2 * sxy) / qq;
        const auto *l = tab.l;
        double hp = l[q] - l[m] - l[q - m], hy = l[q] - l[n] - l[q - n];
        double hb = l[q] - l[n11] - l[n10] - l[n01] - l[n00];
        s[3][j] = safe(hp + hy - hb, std::min(hp, hy));
        // Chance-corrected agreement on labels, correctness and a
        // uniform wrong-label model, followed by shared-error agreement.
        s[4][j] = safe(same * q - dot, double(qq - dot));
        double e = m * n + (q - m) * (q - n);
        s[5][j] = safe((n11 + n00) * q - e, qq - e);
        e = m * n + (q - m) * (q - n) / (C - 1.);
        s[6][j] = safe(same * q - e, qq - e);
        s[7][j] = safe(hit, n00);
        // Centered alignment of the label kernels and error-set Jaccard.
        long long cross = 0;
        for (int i = 0; i < q; i++)
            cross += 1LL * px[p[i]] * py[y[i]];
        double denx = double(sp * qq - 2LL * q * u3 + 1LL * sp * sp);
        double deny = double(sy * qq - 2LL * q * v3 + 1LL * sy * sy);
        double num = double(sxy * qq - 2LL * q * cross + 1LL * sp * sy);
        s[10][j] = denx > 0 && deny > 0 ? num / std::sqrt(denx * deny) : 0;
        s[11][j] = safe(n00, q - n11);
    }
    for (int i = 0; i < Q; i++)
        xy[p[i] * C + y[i]] = 0;
}
} // namespace

extern "C" API int focus_score(int count, int C, const Label *reg, const Label *truth,
                               const Label *fit, const Label *test, u8 *winners, double *gaps,
                               double *audit) try {
    // The count in a cell cannot exceed 64. The squared norm is shared by
    // all queried labels. One byte per (query, class, origin, depth) suffices.
    std::vector<u8> lut(Q * C * H);
    std::vector<unsigned> norm(Q * H);
    std::vector<Trace> bank(R * H);
    const Entropy tab;
    double logp[R + 1];
    for (int n = 0; n <= R; n++)
        logp[n] = std::log((1. + n) / (R + double(C)));
    for (int r = 0; r < R; r++)
        for (int h = 0; h < H; h++) {
            const auto *x = fit + (r * H + h) * Q;
            bank[((h / D) * R + r) * D + h % D].build(x, truth);
            for (int t = 0; t < Q; t++) {
                auto &n = lut[(t * C + x[t]) * H + h];
                norm[t * H + h] += 2 * n + 1;
                ++n;
            }
        }
    // Allocate before entering the worker region so allocation errors can
    // be reported to the caller without an exception crossing the C ABI.
#ifdef _OPENMP
    const int workers = std::min(3, omp_get_max_threads());
#else
    const int workers = 1;
#endif
    std::vector<Label> cells(workers * C * C);
#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
#endif
    {
        Label *xy = cells.data();
#ifdef _OPENMP
        xy += omp_get_thread_num() * C * C;
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < count; i++) {
            const auto *y = test + i * Q;
            Trace trace;
            trace.build(y, truth);
            Scores s = {};
            double nb[H] = {};
            int rp[H] = {};
            for (int t = 0, k = 0; t < Q; t++) {
                auto row = lut.data() + (t * C + y[t]) * H;
                for (int h = 0; h < H; h++) {
                    nb[h] += logp[row[h]];
                    // Exact dyadic replay weights in units of 1 / 8192.
                    rp[h] += 128 * int(row[h]) - int(norm[t * H + h]);
                }
                int q = t + 1;
                if (q != (16 << k))
                    continue;
                for (int j = 0; j < J; j++) {
                    int h = j * D;
                    s[k][8][j] = *std::max_element(nb + h, nb + h + D) / q;
                    s[k][9][j] = *std::max_element(rp + h, rp + h + D) / (8192. * q);
                }
                ++k;
            }
            // Pairwise comparisons exclude the independent origin.
            for (int j = 1; j < J; j++)
                compare(s, j, C, reg + (j - 1) * Q, y, truth, xy, tab);
            families(s, tab, bank.data(), trace);
            for (int k = 0; k < B; k++)
                for (int m = 0; m < M; m++) {
                    int idx = (i * B + k) * M + m;
                    if (audit)
                        std::copy_n(s[k][m], J, audit + idx * J);
                    int first = (m == 8 || m == 9 || m == 12) ? 0 : 1;
                    int winner = -1;
                    double high = -1e100, runner = -1e100;
                    for (int j = first; j < J; j++) {
                        double a = s[k][m][j];
                        if (a > high) {
                            runner = high;
                            high = a;
                            winner = j;
                        } else
                            runner = std::max(runner, a);
                    }
                    winners[idx] = u8(winner);
                    gaps[idx] = (winner == 0 || high - runner <= 1e-12)
                                    ? 0
                                    : (high - runner) * std::sqrt(double(16 << k));
                }
        }
    }
    return 0;
} catch (const std::bad_alloc &) {
    return 1;
}
