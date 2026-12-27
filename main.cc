#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <cstring>
#include <cmath>
#include <thread>
#include <atomic>
#include "chess.hpp"
#include "nnue_data.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace chess;

constexpr int HIDDEN = 512;

struct NNUEWeights {
    int16_t ft_w[768][HIDDEN];
    int16_t ft_b[HIDDEN];
    int16_t out_w[HIDDEN * 2];
    int32_t out_b;
};

const NNUEWeights* net = reinterpret_cast<const NNUEWeights*>(NNUE_BIN);

struct Accumulator {
    alignas(64) int16_t white[HIDDEN];
    alignas(64) int16_t black[HIDDEN];
};

inline int pieceIndex(Piece p) {
    int pt = static_cast<int>(p.type());
    return (p.color() == Color::WHITE) ? pt : (pt + 6);
}

inline void addFeature(Accumulator& acc, Piece p, int sq) {
    int wp = pieceIndex(p);
    int bp = (wp + 6) % 12;
    const int16_t* wW = net->ft_w[wp * 64 + sq];
    const int16_t* bW = net->ft_w[bp * 64 + (sq ^ 56)];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 16) {
        _mm256_store_si256((__m256i*)&acc.white[i], _mm256_add_epi16(_mm256_load_si256((const __m256i*)&acc.white[i]), _mm256_loadu_si256((const __m256i*)&wW[i])));
        _mm256_store_si256((__m256i*)&acc.black[i], _mm256_add_epi16(_mm256_load_si256((const __m256i*)&acc.black[i]), _mm256_loadu_si256((const __m256i*)&bW[i])));
    }
#elif defined(__ARM_NEON)
    for (int i = 0; i < HIDDEN; i += 8) {
        vst1q_s16(&acc.white[i], vaddq_s16(vld1q_s16(&acc.white[i]), vld1q_s16(&wW[i])));
        vst1q_s16(&acc.black[i], vaddq_s16(vld1q_s16(&acc.black[i]), vld1q_s16(&bW[i])));
    }
#else
    for (int i = 0; i < HIDDEN; i++) { acc.white[i] += wW[i]; acc.black[i] += bW[i]; }
#endif
}

inline void subFeature(Accumulator& acc, Piece p, int sq) {
    int wp = pieceIndex(p);
    int bp = (wp + 6) % 12;
    const int16_t* wW = net->ft_w[wp * 64 + sq];
    const int16_t* bW = net->ft_w[bp * 64 + (sq ^ 56)];
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN; i += 16) {
        _mm256_store_si256((__m256i*)&acc.white[i], _mm256_sub_epi16(_mm256_load_si256((const __m256i*)&acc.white[i]), _mm256_loadu_si256((const __m256i*)&wW[i])));
        _mm256_store_si256((__m256i*)&acc.black[i], _mm256_sub_epi16(_mm256_load_si256((const __m256i*)&acc.black[i]), _mm256_loadu_si256((const __m256i*)&bW[i])));
    }
#elif defined(__ARM_NEON)
    for (int i = 0; i < HIDDEN; i += 8) {
        vst1q_s16(&acc.white[i], vsubq_s16(vld1q_s16(&acc.white[i]), vld1q_s16(&wW[i])));
        vst1q_s16(&acc.black[i], vsubq_s16(vld1q_s16(&acc.black[i]), vld1q_s16(&bW[i])));
    }
#else
    for (int i = 0; i < HIDDEN; i++) { acc.white[i] -= wW[i]; acc.black[i] -= bW[i]; }
#endif
}

void refreshAccumulator(const Board& b, Accumulator& acc) {
    std::memcpy(acc.white, net->ft_b, sizeof(acc.white));
    std::memcpy(acc.black, net->ft_b, sizeof(acc.black));
    Bitboard occ = b.occ();
    while (occ) {
        int sq = occ.pop();
        addFeature(acc, b.at(Square(sq)), sq);
    }
}

int evaluateNNUE(const Accumulator& acc, Color stm) {
    const int16_t* us = (stm == Color::WHITE) ? acc.white : acc.black;
    const int16_t* them = (stm == Color::WHITE) ? acc.black : acc.white;
    int64_t sum = 0;
    for (int i = 0; i < HIDDEN; i++) {
        int32_t v = std::clamp<int32_t>(us[i], 0, 128);
        sum += static_cast<int64_t>(v * v) * net->out_w[i];
    }
    for (int i = 0; i < HIDDEN; i++) {
        int32_t v = std::clamp<int32_t>(them[i], 0, 128);
        sum += static_cast<int64_t>(v * v) * net->out_w[HIDDEN + i];
    }
    double logit = (static_cast<double>(sum) / 16384.0 + static_cast<double>(net->out_b)) / 16384.0;
    logit = std::clamp(logit, -8.0, 8.0);
    return static_cast<int>(logit * 400.0);
}

// Lockless Transposition Table สำหรับ Multi-Threading (Lazy SMP)
struct TTEntry {
    std::atomic<uint64_t> key;
    std::atomic<uint64_t> data;
};

std::vector<TTEntry> tt;
uint64_t ttSize = 0;
int lmrTable[64][64];

void resizeTT(int mb) {
    ttSize = std::max<uint64_t>(1024, (static_cast<uint64_t>(mb) * 1024ULL * 1024ULL) / sizeof(TTEntry));
    tt = std::vector<TTEntry>(ttSize);
    for (uint64_t i = 0; i < ttSize; i++) {
        tt[i].key.store(0, std::memory_order_relaxed);
        tt[i].data.store(0, std::memory_order_relaxed);
    }
}

inline uint64_t packTT(int16_t score, uint8_t depth, uint8_t flag, uint16_t moveRaw) {
    return (static_cast<uint64_t>(static_cast<uint16_t>(score))) |
           (static_cast<uint64_t>(depth) << 16) |
           (static_cast<uint64_t>(flag) << 24) |
           (static_cast<uint64_t>(moveRaw) << 32);
}

inline void storeTT(uint64_t hash, int16_t score, uint8_t depth, uint8_t flag, Move m) {
    uint64_t d = packTT(score, depth, flag, m.move());
    TTEntry& e = tt[hash % ttSize];
    e.key.store(hash ^ d, std::memory_order_relaxed);
    e.data.store(d, std::memory_order_relaxed);
}

inline bool probeTT(uint64_t hash, int16_t& score, uint8_t& depth, uint8_t& flag, Move& m) {
    TTEntry& e = tt[hash % ttSize];
    uint64_t k = e.key.load(std::memory_order_relaxed);
    uint64_t d = e.data.load(std::memory_order_relaxed);
    if ((k ^ d) == hash && d != 0) {
        score = static_cast<int16_t>(d & 0xFFFF);
        depth = static_cast<uint8_t>((d >> 16) & 0xFF);
        flag  = static_cast<uint8_t>((d >> 24) & 0xFF);
        m     = Move(static_cast<uint16_t>((d >> 32) & 0xFFFF));
        return true;
    }
    return false;
}
int pieceVal(PieceType pt) {
    if (pt == PieceType::PAWN) return 100; if (pt == PieceType::KNIGHT) return 325;
    if (pt == PieceType::BISHOP) return 335; if (pt == PieceType::ROOK) return 500;
    if (pt == PieceType::QUEEN) return 960; return 0;
}

std::atomic<bool> globalStop{false};
std::atomic<uint64_t> globalNodes{0};

struct Worker {
    Accumulator accStack[64];
    Move k1[64], k2[64], prevMoves[64];
    int hist[2][64][64];
    int contHist[12][64][12][64];
    int corrHist[2][16384];
    uint64_t localNodes = 0;
    int threadId = 0;
    std::chrono::steady_clock::time_point startTime;
    int64_t hardLimitMs = 1000;

    Worker(int tid) : threadId(tid) {
        std::memset(k1, 0, sizeof(k1)); std::memset(k2, 0, sizeof(k2));
        std::memset(prevMoves, 0, sizeof(prevMoves)); std::memset(hist, 0, sizeof(hist));
        std::memset(contHist, 0, sizeof(contHist)); std::memset(corrHist, 0, sizeof(corrHist));
    }

    int getCorrectedEval(const Board& b, int ply) {
        int raw = evaluateNNUE(accStack[ply], b.sideToMove());
        int c = (b.sideToMove() == Color::WHITE) ? 0 : 1;
        return std::clamp(raw + corrHist[c][b.hash() & 16383] / 64, -29000, 29000);
    }

    void updateCorrection(const Board& b, int depth, int diff) {
        int c = (b.sideToMove() == Color::WHITE) ? 0 : 1;
        int& entry = corrHist[c][b.hash() & 16383];
        int w = std::min(16, depth + 1);
        entry = std::clamp((entry * (256 - w) + diff * 64 * w) / 256, -8192, 8192);
    }

    void updateAccMakeMove(const Board& b, const Move& m, int ply) {
        accStack[ply + 1] = accStack[ply];
        Accumulator& next = accStack[ply + 1];
        Piece moved = b.at(m.from());
        int from = m.from().index(), to = m.to().index();
        subFeature(next, moved, from);
        if (m.typeOf() == Move::CASTLING) {
            bool ks = (to > from);
            int rF = (b.sideToMove() == Color::WHITE) ? (ks ? 7 : 0) : (ks ? 63 : 56);
            int rT = (b.sideToMove() == Color::WHITE) ? (ks ? 5 : 3) : (ks ? 61 : 59);
            int kT = (b.sideToMove() == Color::WHITE) ? (ks ? 6 : 2) : (ks ? 62 : 58);
            Piece rk = (b.sideToMove() == Color::WHITE) ? Piece::WHITEROOK : Piece::BLACKROOK;
            addFeature(next, moved, kT); subFeature(next, rk, rF); addFeature(next, rk, rT);
            return;
        }
        if (m.typeOf() == Move::ENPASSANT) {
            int cSq = (b.sideToMove() == Color::WHITE) ? (to - 8) : (to + 8);
            subFeature(next, b.at(Square(cSq)), cSq);
        } else if (b.isCapture(m)) subFeature(next, b.at(m.to()), to);
        if (m.typeOf() == Move::PROMOTION) addFeature(next, Piece(m.promotionType(), b.sideToMove()), to);
        else addFeature(next, moved, to);
    }

    int scoreMove(const Board& b, const Move& m, Move ttMove, int ply) {
        if (m == ttMove) return 2000000;
        if (b.isCapture(m)) return 100000 + 10 * pieceVal(b.at(m.to()).type()) - pieceVal(b.at(m.from()).type());
        if (m.typeOf() == Move::PROMOTION) return 90000 + pieceVal(m.promotionType());
        if (ply < 64 && m == k1[ply]) return 80000;
        if (ply < 64 && m == k2[ply]) return 75000;
        int sc = hist[(b.sideToMove() == Color::WHITE) ? 0 : 1][m.from().index()][m.to().index()];
        if (ply > 0 && prevMoves[ply - 1] != Move::NO_MOVE) {
            int pIdx = pieceIndex(b.at(m.from()));
            sc += contHist[pIdx][prevMoves[ply - 1].to().index()][pIdx][m.to().index()];
        }
        return sc;
    }

    int qSearch(Board& b, int alpha, int beta, int ply) {
        if ((++localNodes & 2047) == 0) {
            globalNodes.fetch_add(2048, std::memory_order_relaxed);
            if (threadId == 0) {
                auto el = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime).count();
                if (el >= hardLimitMs) globalStop.store(true, std::memory_order_relaxed);
            }
        }
        if (globalStop.load(std::memory_order_relaxed) || ply >= 62) return getCorrectedEval(b, ply);
        int pat = getCorrectedEval(b, ply);
        if (pat >= beta) return beta;
        if (pat > alpha) alpha = pat;

        Movelist moves;
        movegen::legalmoves<movegen::MoveGenType::CAPTURE>(moves, b);
        std::sort(moves.begin(), moves.end(), [&](const Move& a, const Move& c) { return scoreMove(b, a, Move::NO_MOVE, ply) > scoreMove(b, c, Move::NO_MOVE, ply); });
        for (const auto& m : moves) {
            if (pat + pieceVal(b.at(m.to()).type()) + 140 < alpha && m.typeOf() != Move::PROMOTION) continue;
            updateAccMakeMove(b, m, ply); prevMoves[ply] = m; b.makeMove(m);
            int s = -qSearch(b, -beta, -alpha, ply + 1);
            b.unmakeMove(m);
            if (globalStop.load(std::memory_order_relaxed)) return 0;
            if (s >= beta) return beta;
            if (s > alpha) alpha = s;
        }
        return alpha;
    }

    int ab(Board& b, int depth, int alpha, int beta, int ply, bool cutNode) {
        if ((++localNodes & 2047) == 0) {
            globalNodes.fetch_add(2048, std::memory_order_relaxed);
            if (threadId == 0) {
                auto el = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime).count();
                if (el >= hardLimitMs) globalStop.store(true, std::memory_order_relaxed);
            }
        }
        if (globalStop.load(std::memory_order_relaxed) || ply >= 62) return getCorrectedEval(b, ply);
        if (ply > 0 && b.isRepetition(1)) return 0;

        bool inCheck = b.inCheck();
        if (inCheck && ply < 32) depth++;
        if (depth <= 0) return qSearch(b, alpha, beta, ply);

        bool pvNode = (beta - alpha > 1);
        uint64_t key = b.hash();
        int16_t ttScore = 0; uint8_t ttDepth = 0, ttFlag = 0; Move rawTTMove = Move::NO_MOVE, ttMove = Move::NO_MOVE;
        bool ttHit = probeTT(key, ttScore, ttDepth, ttFlag, rawTTMove);

        Movelist moves;
        movegen::legalmoves(moves, b);
        if (moves.empty()) return inCheck ? (-100000 + ply) : 0;

        if (ttHit) {
            for (const auto& cm : moves) if (cm == rawTTMove) { ttMove = rawTTMove; break; }
            if (!pvNode && ply > 0 && ttDepth >= depth) {
                if (ttFlag == 1) return ttScore;
                if (ttFlag == 2 && ttScore >= beta) return ttScore;
                if (ttFlag == 3 && ttScore <= alpha) return ttScore;
            }
        }

        int eval = getCorrectedEval(b, ply);
        if (!pvNode && !inCheck && ply > 0 && depth <= 6 && eval - 85 * depth >= beta) return eval;

        if (!pvNode && !inCheck && depth >= 3 && ply > 0 && eval >= beta) {
            int R = 3 + depth / 4 + std::min(3, (eval - beta) / 180);
            accStack[ply + 1] = accStack[ply]; prevMoves[ply] = Move::NO_MOVE;
            b.makeNullMove();
            int s = -ab(b, depth - R, -beta, -beta + 1, ply + 1, !cutNode);
            b.unmakeNullMove();
            if (globalStop.load(std::memory_order_relaxed)) return 0;
            if (s >= beta) return beta;
        }

        std::sort(moves.begin(), moves.end(), [&](const Move& a, const Move& c) { return scoreMove(b, a, ttMove, ply) > scoreMove(b, c, ttMove, ply); });

        int bestS = -999999, origA = alpha, searched = 0;
        Move bestM = moves.at(0);

        for (const auto& m : moves) {
            bool cap = b.isCapture(m), promo = (m.typeOf() == Move::PROMOTION);
            if (!pvNode && !inCheck && !cap && !promo && ply > 0 && depth <= 5 && searched >= (3 + depth * depth) / 2) {
                searched++; continue;
            }
            int ext = (m == ttMove && depth >= 7 && ttFlag != 3 && ttDepth >= depth - 3) ? 1 : 0;
            updateAccMakeMove(b, m, ply); prevMoves[ply] = m; b.makeMove(m);
            int s;
            if (searched == 0) {
                s = -ab(b, depth - 1 + ext, -beta, -alpha, ply + 1, false);
            } else {
                int r = (searched >= 2 && depth >= 2 && !inCheck && !cap && !promo) ? lmrTable[std::min(63, depth)][std::min(63, searched)] : 0;
                if (cutNode && r > 0) r++;
                r = std::min(depth - 2, std::max(0, r));
                s = -ab(b, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if (s > alpha && r > 0) s = -ab(b, depth - 1, -alpha - 1, -alpha, ply + 1, !cutNode);
                if (s > alpha && s < beta) s = -ab(b, depth - 1, -beta, -alpha, ply + 1, false);
            }
            b.unmakeMove(m);
            if (globalStop.load(std::memory_order_relaxed)) return 0;
            searched++;

            if (s > bestS) { bestS = s; bestM = m; }
            if (s > alpha) {
                alpha = s;
                if (!cap) {
                    int bonus = depth * depth;
                    int& hh = hist[(b.sideToMove() == Color::WHITE) ? 0 : 1][m.from().index()][m.to().index()];
                    hh = std::min(30000, hh + bonus);
                    if (ply > 0 && prevMoves[ply - 1] != Move::NO_MOVE) {
                        int pIdx = pieceIndex(b.at(m.from()));
                        int& ch = contHist[pIdx][prevMoves[ply - 1].to().index()][pIdx][m.to().index()];
                        ch = std::min(30000, ch + bonus);
                    }
                }
            }
            if (alpha >= beta) {
                if (!cap && ply < 64) { k2[ply] = k1[ply]; k1[ply] = m; }
                break;
            }
        }

        uint8_t flag = (bestS <= origA) ? 3 : ((bestS >= beta) ? 2 : 1);
        if (!inCheck && (flag == 1 || (flag == 2 && bestS > eval) || (flag == 3 && bestS < eval))) {
            updateCorrection(b, depth, bestS - eval);
        }
        storeTT(key, static_cast<int16_t>(std::clamp(bestS, -30000, 30000)), static_cast<uint8_t>(depth), flag, bestM);
        return bestS;
    }

    Move searchRoot(Board b, int64_t softMs, int64_t hardMs, int maxDepth) {
        startTime = std::chrono::steady_clock::now();
        hardLimitMs = hardMs;
        refreshAccumulator(b, accStack[0]);

        Movelist moves; movegen::legalmoves(moves, b);
        if (moves.empty()) return Move::NO_MOVE;
        Move bestMove = moves.at(0);
        if (moves.size() == 1 && threadId == 0) {
            std::cout << "info depth 1 score cp " << getCorrectedEval(b, 0) << " nodes 1 time 0 pv " << uci::moveToUci(bestMove) << "\n" << std::flush;
            return bestMove;
        }

        int prevScore = 0;
        int startD = 1 + (threadId % 3);
        for (int d = startD; d <= maxDepth; d++) {
            int alpha = (d >= 4) ? (prevScore - 35) : -999999;
            int beta  = (d >= 4) ? (prevScore + 35) : 999999;
            int score = ab(b, d, alpha, beta, 0, false);
            if (!globalStop.load(std::memory_order_relaxed) && (score <= alpha || score >= beta)) {
                score = ab(b, d, -999999, 999999, 0, false);
            }
            if (globalStop.load(std::memory_order_relaxed)) break;
            prevScore = score;

            int16_t ts; uint8_t td, tf; Move tm;
            if (probeTT(b.hash(), ts, td, tf, tm)) {
                for (const auto& cm : moves) if (cm == tm) { bestMove = tm; break; }
            }

            if (threadId == 0) {
                auto el = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime).count());
                uint64_t totN = globalNodes.load(std::memory_order_relaxed) + localNodes;
                uint64_t nps = (totN * 1000ULL) / el;
                std::cout << "info depth " << d << " score cp " << score << " nodes " << totN << " nps " << nps << " time " << el << " pv " << uci::moveToUci(bestMove) << "\n" << std::flush;
                if (el >= softMs) {
                    globalStop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }
        return bestMove;
    }
};

int main() {
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmrTable[d][m] = static_cast<int>(0.75 + std::log(d) * std::log(m) / 2.25);
    resizeTT(128);
    int numThreads = 1;
    int moveOverhead = 30;
    Board board;
    std::string line, token;

    while (std::getline(std::cin, line)) {
        std::istringstream iss(line); iss >> token;
        if (token == "uci") {
            std::cout << "id name Nova3500 NNUE 1.0\n"
                      << "id author Sittra\n"
                      << "option name Hash type spin default 128 min 16 max 4096\n"
                      << "option name Threads type spin default 1 min 1 max 128\n"
                      << "option name Move Overhead type spin default 30 min 0 max 5000\n"
                      << "option name Clear Hash type button\n"
                      << "uciok\n" << std::flush;
        } else if (token == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (token == "setoption") {
            std::string name, val, word;
            while (iss >> word) {
                if (word == "name") { name = ""; while (iss >> word && word != "value") name += (name.empty() ? "" : " ") + word; }
                if (word == "value") { iss >> val; }
            }
            if (name == "Hash") resizeTT(std::stoi(val));
            else if (name == "Threads") numThreads = std::clamp(std::stoi(val), 1, 128);
            else if (name == "Move Overhead") moveOverhead = std::clamp(std::stoi(val), 0, 5000);
            else if (name == "Clear Hash") resizeTT(128);
        } else if (token == "ucinewgame") {
            for (uint64_t i = 0; i < ttSize; i++) { tt[i].key.store(0); tt[i].data.store(0); }
        } else if (token == "position") {
            std::string sub; iss >> sub;
            if (sub == "startpos") {
                board.setFen(constants::STARTPOS);
                if (iss >> sub && sub == "moves") while (iss >> sub) board.makeMove(uci::uciToMove(board, sub));
            } else if (sub == "fen") {
                std::string fen, part;
                while (iss >> part && part != "moves") fen += part + " ";
                board.setFen(fen);
                if (part == "moves") while (iss >> sub) board.makeMove(uci::uciToMove(board, sub));
            }
        } else if (token == "go") {
            int64_t wtime = -1, btime = -1, winc = 0, binc = 0, movetime = -1, movestogo = 30;
            int maxDepth = 64;
            bool infinite = false;
            while (iss >> token) {
                if (token == "wtime") iss >> wtime;
                else if (token == "btime") iss >> btime;
                else if (token == "winc") iss >> winc;
                else if (token == "binc") iss >> binc;
                else if (token == "movetime") iss >> movetime;
                else if (token == "movestogo") iss >> movestogo;
                else if (token == "depth") iss >> maxDepth;
                else if (token == "infinite") infinite = true;
            }
            int64_t softMs = 1000, hardMs = 5000;
            if (infinite) {
                softMs = 3600000; hardMs = 3600000;
            } else if (movetime > 0) {
                softMs = std::max<int64_t>(10, movetime - moveOverhead);
                hardMs = softMs;
            } else {
                int64_t myTime = (board.sideToMove() == Color::WHITE) ? wtime : btime;
                int64_t myInc  = (board.sideToMove() == Color::WHITE) ? winc : binc;
                if (myTime > 0) {
                    int64_t avail = std::max<int64_t>(20, myTime - moveOverhead);
                    softMs = std::min<int64_t>(avail / 2, avail / std::max<int64_t>(15, movestogo) + (myInc * 3) / 4);
                    hardMs = std::min<int64_t>(avail - 10, softMs * 3);
                }
            }

            globalStop.store(false, std::memory_order_relaxed);
            globalNodes.store(0, std::memory_order_relaxed);

            std::vector<std::thread> threads;
            Move mainBest = Move::NO_MOVE;
            for (int t = 1; t < numThreads; t++) {
                threads.emplace_back([&, t]() {
                    Worker* w = new Worker(t);
                    w->searchRoot(board, softMs, hardMs, maxDepth);
                    delete w;
                });
            }
            Worker* mainW = new Worker(0);
            mainBest = mainW->searchRoot(board, softMs, hardMs, maxDepth);
            delete mainW;

            globalStop.store(true, std::memory_order_relaxed);
            for (auto& th : threads) if (th.joinable()) th.join();

            std::cout << "bestmove " << uci::moveToUci(mainBest) << "\n" << std::flush;
        } else if (token == "stop") {
            globalStop.store(true, std::memory_order_relaxed);
        } else if (token == "quit") {
            globalStop.store(true, std::memory_order_relaxed);
            break;
        }
    }
    return 0;
}
