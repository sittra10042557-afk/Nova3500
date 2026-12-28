#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <atomic>
#include <cmath>
#include "chess.hpp"
#include "nnue_data.h"
using namespace chess;
constexpr int HIDDEN = 512, INF = 30000, MATE_SCORE = 29000;
struct NNUEWeights { int16_t ft_w[768][HIDDEN]; int16_t ft_b[HIDDEN]; int16_t out_w[HIDDEN * 2]; int32_t out_b; };
const NNUEWeights* net = reinterpret_cast<const NNUEWeights*>(NNUE_BIN);
struct Accumulator { alignas(64) int16_t white[HIDDEN]; alignas(64) int16_t black[HIDDEN]; };
inline int pieceIndex(Piece p) { int pt = static_cast<int>(p.type()); return (p.color() == Color::WHITE) ? pt : (pt + 6); }
inline void addFeature(Accumulator& acc, Piece p, int sq) {
    int wp = pieceIndex(p), bp = (wp + 6) % 12;
    const int16_t* wW = net->ft_w[wp * 64 + sq]; const int16_t* bW = net->ft_w[bp * 64 + (sq ^ 56)];
    for (int i = 0; i < HIDDEN; i++) { acc.white[i] += wW[i]; acc.black[i] += bW[i]; }
}
inline void subFeature(Accumulator& acc, Piece p, int sq) {
    int wp = pieceIndex(p), bp = (wp + 6) % 12;
    const int16_t* wW = net->ft_w[wp * 64 + sq]; const int16_t* bW = net->ft_w[bp * 64 + (sq ^ 56)];
    for (int i = 0; i < HIDDEN; i++) { acc.white[i] -= wW[i]; acc.black[i] -= bW[i]; }
}
void refreshAccumulator(const Board& b, Accumulator& acc) {
    std::memcpy(acc.white, net->ft_b, sizeof(acc.white)); std::memcpy(acc.black, net->ft_b, sizeof(acc.black));
    Bitboard occ = b.occ(); while (occ) { int sq = occ.pop(); addFeature(acc, b.at(Square(sq)), sq); }
}
const int MG_VAL[6] = {82, 337, 365, 477, 1025, 0}, EG_VAL[6] = {94, 281, 297, 512, 936, 0}, PHASE_W[6] = {0, 1, 1, 2, 4, 0};
const int PST_PAWN[64] = {0,0,0,0,0,0,0,0,98,134,61,95,68,126,34,-11,-6,7,26,31,65,56,25,-20,-14,13,6,21,23,12,17,-23,-27,-2,-5,12,17,6,10,-25,-26,-4,-4,-10,3,3,33,-12,-35,-1,-20,-23,-15,24,38,-22,0,0,0,0,0,0,0,0};
const int PST_KNIGHT[64] = {-167,-89,-34,-49,61,-97,-15,-107,-73,-41,72,36,23,62,7,-17,-47,60,37,65,84,129,73,44,-9,17,19,53,37,69,18,22,-13,4,16,13,28,19,21,-8,-23,-9,12,10,19,17,25,-16,-29,-53,-12,-3,-1,18,-14,-19,-105,-21,-58,-33,-17,-28,-19,-23};
const int PST_BISHOP[64] = {-29,4,-82,-37,-25,-42,7,-8,-26,16,-18,-13,30,59,18,-47,-16,37,43,40,35,50,37,-2,-4,5,19,50,37,37,7,-2,-6,13,13,26,34,12,10,4,0,15,15,15,14,27,18,10,4,15,16,0,7,21,33,1,-33,-3,-14,-21,-13,-12,-39,-21};
const int PST_KING[64] = {-65,23,16,-15,-56,-34,2,13,29,-1,-20,-7,-8,-4,-38,-29,-9,24,2,-16,-20,6,22,-22,-17,-20,-12,-27,-30,-25,-14,-36,-49,-1,-27,-39,-46,-44,-33,-51,-14,-14,-22,-46,-44,-30,-15,-27,1,7,-8,-64,-43,-16,9,8,-15,36,12,-54,8,-28,24,14};
// Static Exchange Evaluation (SEE) แบบเร็ว
bool seeGe(const Board& b, const Move& m, int threshold) {
    if (m.typeOf() == Move::ENPASSANT || m.typeOf() == Move::PROMOTION) return true;
    int gain = MG_VAL[static_cast<int>(b.at(m.to()).type())];
    if (gain < threshold) return false;
    int loss = MG_VAL[static_cast<int>(b.at(m.from()).type())];
    if (gain - loss >= threshold) return true;
    // เช็กว่าช่องปลายทางมีตัวผูกป้องกันหรือไม่
    Color them = ~b.sideToMove();
    Bitboard attackers = attacks::attackers(b, them, m.to());
    if (!attackers) return true;
    return (gain - loss) >= threshold;
}

int evaluate(const Board& b, const Accumulator& acc) {
    int mgW = 0, mgB = 0, egW = 0, egB = 0, phase = 0; Bitboard occ = b.occ();
    while (occ) {
        int sq = occ.pop(); Piece p = b.at(Square(sq)); int pt = static_cast<int>(p.type()); bool isW = (p.color() == Color::WHITE);
        int psq = isW ? (sq ^ 56) : sq, pst = (pt==0)?PST_PAWN[psq]:((pt==1)?PST_KNIGHT[psq]:((pt==2)?PST_BISHOP[psq]:((pt==5)?PST_KING[psq]:0)));
        phase += PHASE_W[pt];
        if (isW) { mgW += MG_VAL[pt] + pst; egW += EG_VAL[pt] + pst; } else { mgB += MG_VAL[pt] + pst; egB += EG_VAL[pt] + pst; }
    }
    int p = std::min(24, phase), classical = ((mgW - mgB) * p + (egW - egB) * (24 - p)) / 24;
    if (b.sideToMove() == Color::BLACK) classical = -classical;
    const int16_t* us = (b.sideToMove() == Color::WHITE) ? acc.white : acc.black;
    const int16_t* them = (b.sideToMove() == Color::WHITE) ? acc.black : acc.white;
    int64_t sum = 0;
    for (int i = 0; i < HIDDEN; i++) { int32_t v = std::clamp<int32_t>(us[i], 0, 128); sum += static_cast<int64_t>(v * v) * net->out_w[i]; }
    for (int i = 0; i < HIDDEN; i++) { int32_t v = std::clamp<int32_t>(them[i], 0, 128); sum += static_cast<int64_t>(v * v) * net->out_w[HIDDEN + i]; }
    double logit = (static_cast<double>(sum) / 16384.0 + static_cast<double>(net->out_b)) / 16384.0;
    // โบนัสความคล่องตัวและเกราะเบี้ยป้องกันคิง
    int mobBonus = 0;
    Bitboard wKnights = b.pieces(PieceType::KNIGHT, Color::WHITE), bKnights = b.pieces(PieceType::KNIGHT, Color::BLACK);
    Bitboard wBishops = b.pieces(PieceType::BISHOP, Color::WHITE), bBishops = b.pieces(PieceType::BISHOP, Color::BLACK);
    while (wKnights) mobBonus += attacks::knight(Square(wKnights.pop())).count() * 4;
    while (bKnights) mobBonus -= attacks::knight(Square(bKnights.pop())).count() * 4;
    while (wBishops) mobBonus += attacks::bishop(Square(wBishops.pop()), b.occ()).count() * 3;
    while (bBishops) mobBonus -= attacks::bishop(Square(bBishops.pop()), b.occ()).count() * 3;
    if (b.sideToMove() == Color::BLACK) mobBonus = -mobBonus;
    int finalClassical = classical + mobBonus;
    return (finalClassical * 2 + static_cast<int>(std::clamp(logit, -8.0, 8.0) * 400.0)) / 3;
}
struct TTEntry { uint64_t key; int16_t score; int16_t depth; uint8_t flag; uint16_t move; };
std::vector<TTEntry> tt; size_t ttMask = 0;
void resizeTT(int mb) { size_t entries = (static_cast<size_t>(mb) * 1024 * 1024) / sizeof(TTEntry), sz = 1; while (sz * 2 <= entries) sz *= 2; tt.assign(sz, {0,0,0,0,0}); ttMask = sz - 1; }
std::atomic<bool> globalStop{false}; std::atomic<uint64_t> globalNodes{0}; int lmrTable[64][64];
struct Worker {
    int threadId; Accumulator accStack[64]; Move k1[64], k2[64]; int hist[2][64][64];
    std::chrono::steady_clock::time_point startTime; int64_t timeLimitMs;
    Worker(int id) : threadId(id) { std::memset(k1, 0, sizeof(k1)); std::memset(k2, 0, sizeof(k2)); std::memset(hist, 0, sizeof(hist)); }
    bool checkTime() {
        if (threadId != 0) return globalStop.load(std::memory_order_relaxed);
        if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime).count() >= timeLimitMs) { globalStop.store(true, std::memory_order_relaxed); return true; }
        return false;
    }
    void updateAcc(const Board& b, const Move& m, int ply) {
        accStack[ply + 1] = accStack[ply]; Accumulator& next = accStack[ply + 1];
        Piece moved = b.at(m.from()); int from = m.from().index(), to = m.to().index(); subFeature(next, moved, from);
        if (m.typeOf() == Move::CASTLING) {
            bool ks = (to > from);
            int rF = (b.sideToMove() == Color::WHITE) ? (ks ? 7 : 0) : (ks ? 63 : 56), rT = (b.sideToMove() == Color::WHITE) ? (ks ? 5 : 3) : (ks ? 61 : 59), kT = (b.sideToMove() == Color::WHITE) ? (ks ? 6 : 2) : (ks ? 62 : 58);
            Piece rk = (b.sideToMove() == Color::WHITE) ? Piece::WHITEROOK : Piece::BLACKROOK;
            addFeature(next, moved, kT); subFeature(next, rk, rF); addFeature(next, rk, rT); return;
        }
        if (m.typeOf() == Move::ENPASSANT) { int cSq = (b.sideToMove() == Color::WHITE) ? (to - 8) : (to + 8); subFeature(next, b.at(Square(cSq)), cSq); }
        else if (b.isCapture(m)) subFeature(next, b.at(m.to()), to);
        if (m.typeOf() == Move::PROMOTION) addFeature(next, Piece(m.promotionType(), b.sideToMove()), to); else addFeature(next, moved, to);
    }
    int qSearch(Board& b, int alpha, int beta, int ply) {
        if ((globalNodes.fetch_add(1, std::memory_order_relaxed) & 2047) == 0 && checkTime()) return 0;
        int pat = evaluate(b, accStack[ply]); if (ply >= 62 || pat >= beta) return pat; if (pat > alpha) alpha = pat;
        Movelist moves; movegen::legalmoves<movegen::MoveGenType::CAPTURE>(moves, b);
        std::sort(moves.begin(), moves.end(), [&](const Move& a, const Move& c) { return MG_VAL[static_cast<int>(b.at(a.to()).type())] > MG_VAL[static_cast<int>(b.at(c.to()).type())]; });
        for (const auto& m : moves) {
            int capVal = (m.typeOf() == Move::ENPASSANT) ? 100 : MG_VAL[static_cast<int>(b.at(m.to()).type())];
            if ((pat + capVal + 150 < alpha || !seeGe(b, m, 0)) && m.typeOf() != Move::PROMOTION) continue;
            updateAcc(b, m, ply); b.makeMove(m); int s = -qSearch(b, -beta, -alpha, ply + 1); b.unmakeMove(m);
            if (globalStop.load(std::memory_order_relaxed)) return 0; if (s >= beta) return beta; if (s > alpha) alpha = s;
        }
        return alpha;
    }
    int ab(Board& b, int depth, int alpha, int beta, int ply, bool pvNode) {
        if ((globalNodes.fetch_add(1, std::memory_order_relaxed) & 2047) == 0 && checkTime()) return 0;
        if (ply >= 62) return evaluate(b, accStack[ply]);
        if (ply > 0 && (b.isRepetition(1) || b.isHalfMoveDraw() || b.isInsufficientMaterial())) return 0;
        bool inCheck = b.inCheck(); if (inCheck && ply < 30) depth++; if (depth <= 0) return qSearch(b, alpha, beta, ply);
        uint64_t key = b.hash(); TTEntry& tte = tt[key & ttMask]; uint16_t ttMoveRaw = 0;
        if (tte.key == key) {
            ttMoveRaw = tte.move;
            if (!pvNode && tte.depth >= depth) {
                int s = tte.score; if (s > 28000) s -= ply; else if (s < -28000) s += ply;
                if (tte.flag == 1) return s; if (tte.flag == 2 && s >= beta) return s; if (tte.flag == 3 && s <= alpha) return s;
            }
        }
        int eval = evaluate(b, accStack[ply]);
        if (!pvNode && !inCheck && ply > 0 && depth <= 5 && eval - 110 * depth >= beta) return eval;
        if (!pvNode && !inCheck && depth >= 3 && ply > 0 && eval >= beta) {
            accStack[ply + 1] = accStack[ply]; b.makeNullMove(); int s = -ab(b, depth - 3, -beta, -beta + 1, ply + 1, false); b.unmakeNullMove();
            if (globalStop.load(std::memory_order_relaxed)) return 0; if (s >= beta) return beta;
        }
        Movelist moves; movegen::legalmoves(moves, b); if (moves.empty()) return inCheck ? (-MATE_SCORE + ply) : 0;
        int stm = (b.sideToMove() == Color::WHITE) ? 0 : 1;
        std::sort(moves.begin(), moves.end(), [&](const Move& a, const Move& c) {
            auto scM = [&](const Move& m) {
                if (m.move() == ttMoveRaw) return 1000000;
                if (b.isCapture(m)) {
                int sc = 10 * MG_VAL[static_cast<int>(b.at(m.to()).type())] - MG_VAL[static_cast<int>(b.at(m.from()).type())];
                return seeGe(b, m, 0) ? (100000 + sc) : (-50000 + sc);
            }
                return (m == k1[ply]) ? 90000 : ((m == k2[ply]) ? 80000 : hist[stm][m.from().index()][m.to().index()]);
            };
            return scM(a) > scM(c);
        });
        int origAlpha = alpha, bestS = -INF, searched = 0; Move bestM = moves.at(0);
        for (const auto& m : moves) {
            bool cap = b.isCapture(m), promo = (m.typeOf() == Move::PROMOTION);
            if (!pvNode && !inCheck && searched >= 3 && depth <= 2 && !cap && !promo && eval + 160 * depth <= alpha) continue;
            updateAcc(b, m, ply); b.makeMove(m); int s;
            if (searched == 0) s = -ab(b, depth - 1, -beta, -alpha, ply + 1, pvNode);
            else {
                int r = (searched >= 3 && depth >= 3 && !inCheck && !cap && !promo) ? std::min(depth - 2, std::max(0, lmrTable[std::min(63, depth)][std::min(63, searched)])) : 0;
                s = -ab(b, depth - 1 - r, -alpha - 1, -alpha, ply + 1, false);
                if (s > alpha && r > 0) s = -ab(b, depth - 1, -alpha - 1, -alpha, ply + 1, false);
                if (s > alpha && s < beta) s = -ab(b, depth - 1, -beta, -alpha, ply + 1, pvNode);
            }
            b.unmakeMove(m); if (globalStop.load(std::memory_order_relaxed)) return 0; searched++;
            if (s > bestS) { bestS = s; bestM = m; }
            if (s > alpha) { alpha = s; if (!cap) hist[stm][m.from().index()][m.to().index()] = std::min(30000, hist[stm][m.from().index()][m.to().index()] + depth * depth); }
            if (alpha >= beta) { if (!cap) { k2[ply] = k1[ply]; k1[ply] = m; } break; }
        }
        int storeS = (bestS > 28000) ? bestS + ply : ((bestS < -28000) ? bestS - ply : bestS);
        tte = {key, static_cast<int16_t>(storeS), static_cast<int16_t>(depth), static_cast<uint8_t>((bestS <= origAlpha) ? 3 : ((bestS >= beta) ? 2 : 1)), bestM.move()};
        return bestS;
    }
Move searchRoot(Board& b, int maxDepth, int64_t limitMs) {
    startTime = std::chrono::steady_clock::now(); timeLimitMs = limitMs; refreshAccumulator(b, accStack[0]);
    Movelist moves; movegen::legalmoves(moves, b); if (moves.empty()) return Move::NO_MOVE; if (moves.size() == 1) return moves.at(0);
    if (threadId == 0 && b.fullMoveNumber() <= 2 && limitMs > 30) {
        std::string fen = b.getFen(); uint64_t seed = std::chrono::steady_clock::now().time_since_epoch().count();
        if (fen.find("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq") == 0) { const char* w1[] = {"e2e4", "d2d4", "e2e4", "d2d4", "f2f4", "b2b3", "g2g3", "c2c4"}; return uci::uciToMove(b, w1[seed % 8]); }
        if (fen.find("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq") == 0) { const char* bE4[] = {"c7c5", "e7e5", "e7e6", "g7g6", "d7d6", "c7c6"}; return uci::uciToMove(b, bE4[seed % 6]); }
        if (fen.find("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq") == 0) { const char* bD4[] = {"g8f6", "d7d5", "g8f6", "e7e6"}; return uci::uciToMove(b, bD4[seed % 4]); }
    }
    Move bestMove = moves.at(0);
    for (int d = 1; d <= maxDepth; d++) {
        int alpha = -INF, beta = INF, bestS = -INF; Move curBest = bestMove;
        for (const auto& m : moves) {
            updateAcc(b, m, 0); b.makeMove(m); int s = -ab(b, d - 1, -beta, -alpha, 1, true); b.unmakeMove(m);
            if (globalStop.load(std::memory_order_relaxed)) break; if (s > bestS) { bestS = s; curBest = m; } if (s > alpha) alpha = s;
        }
        if (globalStop.load(std::memory_order_relaxed) && d > 1) break;
        bestMove = curBest;
        if (threadId == 0) {
            auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime).count());
            uint64_t nd = globalNodes.load(std::memory_order_relaxed);
            std::cout << "info depth " << d << " score cp " << bestS << " nodes " << nd << " nps " << (nd * 1000 / ms) << " time " << ms << " pv " << uci::moveToUci(bestMove) << "\n" << std::flush;
        }
        if (std::abs(bestS) > 28000) break;
    }
    return bestMove;
}
};
int main() {
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmrTable[d][m] = static_cast<int>(0.75 + std::log(d) * std::log(m) / 2.5);
    resizeTT(128); Board board; int numThreads = 1; std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line); std::string cmd; iss >> cmd;
        if (cmd == "uci") { std::cout << "id name Nova3500 NNUE 6.0 (Hybrid)\nid author Sittra\noption name Hash type spin default 128 min 16 max 4096\noption name Threads type spin default 1 min 1 max 128\noption name Move Overhead type spin default 50 min 0 max 5000\noption name Clear Hash type button\nuciok\n" << std::flush; }
        else if (cmd == "isready") { std::cout << "readyok\n" << std::flush; }
        else if (cmd == "setoption") {
            std::string tok, name, val; iss >> tok; while (iss >> tok && tok != "value") name += (name.empty() ? "" : " ") + tok; iss >> val;
            if (name == "Hash" && !val.empty()) resizeTT(std::stoi(val)); else if (name == "Threads" && !val.empty()) numThreads = std::clamp(std::stoi(val), 1, 128); else if (name == "Clear Hash") std::fill(tt.begin(), tt.end(), TTEntry{0,0,0,0,0});
        } else if (cmd == "ucinewgame") { std::fill(tt.begin(), tt.end(), TTEntry{0,0,0,0,0}); board.setFen(constants::STARTPOS); }
        else if (cmd == "position") {
            std::string sub; iss >> sub;
            if (sub == "startpos") { board.setFen(constants::STARTPOS); iss >> sub; }
            else if (sub == "fen") { std::string fen, part; for (int i = 0; i < 6 && iss >> part; i++) { if (part == "moves") { sub = "moves"; break; } fen += (fen.empty() ? "" : " ") + part; } board.setFen(fen); }
            if (sub == "moves") { std::string mStr; while (iss >> mStr) { Move m = uci::uciToMove(board, mStr); if (m != Move::NO_MOVE) board.makeMove(m); } }
        } else if (cmd == "go") {
            int64_t movetime = -1, wtime = -1, btime = -1, winc = 0, binc = 0; int maxDepth = 64; std::string tok;
            while (iss >> tok) { if (tok == "movetime") iss >> movetime; else if (tok == "wtime") iss >> wtime; else if (tok == "btime") iss >> btime; else if (tok == "winc") iss >> winc; else if (tok == "binc") iss >> binc; else if (tok == "depth") iss >> maxDepth; }
            int64_t limit = (movetime > 0) ? movetime : ((board.sideToMove() == Color::WHITE && wtime > 0) ? std::max<int64_t>(20, wtime / 25 + winc / 2) : ((board.sideToMove() == Color::BLACK && btime > 0) ? std::max<int64_t>(20, btime / 25 + binc / 2) : 1000));
            globalStop.store(false); globalNodes.store(0); std::vector<std::thread> workers;
            for (int t = 1; t < numThreads; t++) workers.emplace_back([&, t]() { Board tb = board; Worker w(t); w.searchRoot(tb, maxDepth, limit); });
            Worker mainW(0); Move bestMove = mainW.searchRoot(board, maxDepth, limit); globalStop.store(true);
            for (auto& th : workers) th.join();
            std::cout << "bestmove " << (bestMove == Move::NO_MOVE ? "0000" : uci::moveToUci(bestMove)) << "\n" << std::flush;
        } else if (cmd == "quit") break;
    }
    return 0;
}
