// qe: command-line front end.
#include "engine.h"
#include "gguf.h"
#include "tok_gguf.h"
extern "C" {
#include "sampler.h"
#include "server.h"
}
ik_engine *ik_engine_wrap(Engine *eng);
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include <climits>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Args {
    std::string cmd, model, prompt, file, profile, out, host = "127.0.0.1";
    int port = 8080;
    int n = 256, ctx = 8192, threads = 0, max_gpu_exp = -1, reserve = 350;
    float temp = 0.f, top_p = 0.95f, min_p = 0.f;
    int top_k = 20;
    uint64_t seed = 0;
    bool raw = false, think = false, quiet = false;
    int chunk = 512;
    int q4l_mb = -1;
    int dyn = 16;
    int admit = 8;
};

static std::string exe_dir() {
    char buf[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return ".";
    buf[n] = 0;
    std::string s(buf);
    return s.substr(0, s.rfind('/'));
}

static void usage() {
    fprintf(stderr,
            "usage: qe <command> -m model.gguf [options]\n"
            "commands:\n"
            "  run      generate a reply to -p PROMPT (chat template applied unless --raw)\n"
            "  chat     interactive chat\n"
            "  bench    decode speed: prompt -p (default built-in), -n tokens\n"
            "  ppl      perplexity of the text in -f FILE\n"
            "  profile  run the text in -f FILE and save expert usage to --out FILE\n"
            "  serve    OpenAI-compatible API on --host (127.0.0.1) --port (8080): /v1/chat/completions\n"
            "  cmp      check batched vs token-by-token prompt processing on -f FILE\n"
            "options:\n"
            "  -n N            tokens to generate (default 256)\n"
            "  -c N            context size (default 8192)\n"
            "  -t N            CPU expert threads (default 12)\n"
            "  --temp T        sampling temperature (default 0 = greedy)\n"
            "  --top-k K / --top-p P / --min-p P / --seed S\n"
            "  --think         enable the thinking block (default off)\n"
            "  --raw           do not apply the chat template\n"
            "  --profile FILE  expert usage profile (default: qwen35.prof next to the binary)\n"
            "  --gpu-experts N cap the number of static GPU-resident experts\n"
            "  --dyn N         dynamic expert-cache slots per layer (default 16, limited by free RAM; 0 = off)\n"
            "  --admit W       cache admission: upload after 2 misses within W tokens (default 8; 0 = every miss)\n"
            "  --reserve MB    VRAM to leave free (default 350)\n");
}

static bool parse(int argc, char **argv, Args &a) {
    if (argc < 2) return false;
    a.cmd = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", s.c_str()); exit(1); }
            return argv[++i];
        };
        if (s == "-m") a.model = next();
        else if (s == "-p") a.prompt = next();
        else if (s == "-f") a.file = next();
        else if (s == "-n") a.n = atoi(next());
        else if (s == "-c") a.ctx = atoi(next());
        else if (s == "-t") a.threads = atoi(next());
        else if (s == "--temp") a.temp = atof(next());
        else if (s == "--top-k") a.top_k = atoi(next());
        else if (s == "--top-p") a.top_p = atof(next());
        else if (s == "--min-p") a.min_p = atof(next());
        else if (s == "--seed") a.seed = strtoull(next(), nullptr, 10);
        else if (s == "--think") a.think = true;
        else if (s == "--raw") a.raw = true;
        else if (s == "--profile") a.profile = next();
        else if (s == "--out") a.out = next();
        else if (s == "--gpu-experts") a.max_gpu_exp = atoi(next());
        else if (s == "--reserve") a.reserve = atoi(next());
        else if (s == "-q") a.quiet = true;
        else if (s == "--chunk") a.chunk = atoi(next());
        else if (s == "--q4l-mb") a.q4l_mb = atoi(next());
        else if (s == "--dyn") a.dyn = atoi(next());
        else if (s == "--host") a.host = next();
        else if (s == "--port") a.port = atoi(next());
        else if (s == "--admit") a.admit = atoi(next());
        else { fprintf(stderr, "unknown option %s\n", s.c_str()); return false; }
    }
    if (a.model.empty()) {
        const char *env = getenv("QE_MODEL");
        if (env) a.model = env;
    }
    return !a.model.empty();
}

static std::string read_file(const std::string &p) {
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(1); }
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}

static std::string chat_prompt(const std::string &user, bool think) {
    std::string s = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
    s += think ? "<think>\n" : "<think>\n\n</think>\n\n";
    return s;
}

struct Gen {
    Engine &eng;
    ik_tokenizer *tok;
    std::vector<int> stops;
    ik_sampler smp;
    std::vector<float> logits;
    Gen(Engine &e, ik_tokenizer *t, const Args &a) : eng(e), tok(t) {
        ik_sampler_init(&smp, a.temp, a.top_k, a.top_p, a.seed ? a.seed : (uint64_t)time(nullptr));
        smp.min_p = a.min_p;
        const char *st[] = {"<|im_end|>", "<|endoftext|>"};
        for (auto s : st) {
            int id = ik_tok_find(tok, s);
            if (id >= 0) stops.push_back(id);
        }
        stops.push_back(ik_tok_eos(tok));
        if (a.temp > 0) logits.resize(e.vocab());
    }
    int pick(int argmax) {
        if (smp.temp <= 0) return argmax;
        static ik_dist dist;
        ik_build_dist(&smp, logits.data(), eng.vocab(), &dist);
        return ik_dist_sample(&smp, &dist);
    }
    bool is_stop(int t) {
        for (int s : stops) if (s == t) return true;
        return false;
    }
    void emit(int t) {
        if (ik_tok_is_special(tok, t)) return;
        int len;
        const char *p = ik_tok_piece(tok, t, &len);
        fwrite(p, 1, len, stdout);
        fflush(stdout);
    }
    // returns number of generated tokens; times in *tp (prefill) and *td (decode)
    int run(const std::vector<int> &prompt, int n_max, double *tp, double *td, bool print = true) {
        float *lp = logits.empty() ? nullptr : logits.data();
        double t0 = now_s();
        int am = eng.prefill(prompt.data(), (int)prompt.size(), lp);
        double t1 = now_s();
        int n = 0;
        int t = pick(am);
        while (n < n_max) {
            if (is_stop(t)) break;
            if (print) emit(t);
            n++;
            if (n >= n_max || eng.pos() >= eng.max_ctx()) break;
            am = eng.step(t, lp);
            t = pick(am);
        }
        double t2 = now_s();
        eng.idle(); // park the spinning CPU expert threads until the next request
        *tp = t1 - t0;
        *td = t2 - t1;
        return n;
    }
};

int main(int argc, char **argv) {
    Args a;
    if (!parse(argc, argv, a)) { usage(); return 1; }
    EngineOptions o;
    o.model_path = a.model;
    o.profile_path = a.profile.empty() ? exe_dir() + "/qwen35.prof" : a.profile;
    if (a.cmd == "profile" && a.profile.empty()) o.profile_path = "";
    o.max_ctx = a.ctx;
    o.cpu_threads = a.threads;
    o.max_gpu_experts = a.max_gpu_exp;
    o.vram_reserve_mb = a.reserve;
    o.verbose = !a.quiet;
    o.q4l_budget_mb = a.q4l_mb;
    o.dyn_slots = a.dyn;
    o.cache_admit_window = a.admit;
    Engine eng;
    if (!eng.load(o)) return 1;
    ik_tokenizer *tok = tokenizer_from_gguf(*(const Gguf *)eng.gguf());
    if (!tok) { fprintf(stderr, "no tokenizer in GGUF\n"); return 1; }
    std::vector<int> buf(1 << 20);
    auto encode = [&](const std::string &s, bool special) {
        int n = ik_tok_encode(tok, s.c_str(), special, buf.data(), (int)buf.size());
        return std::vector<int>(buf.begin(), buf.begin() + n);
    };

    if (a.cmd == "run" || a.cmd == "bench") {
        std::string p = a.prompt;
        if (p.empty()) p = "Write a detailed explanation of how a CPU cache hierarchy works, including L1, L2 and L3 caches, cache lines, associativity and replacement policies.";
        std::vector<int> toks = a.raw ? encode(p, false) : encode(chat_prompt(p, a.think), true);
        Gen gen(eng, tok, a);
        double tp, td;
        int n = gen.run(toks, a.n, &tp, &td, a.cmd == "run");
        printf("\n");
        fprintf(stderr, "\n[prompt %zu tok, %.2f s, %.1f tok/s | generated %d tok, %.2f s, %.2f tok/s]\n", toks.size(), tp,
                toks.size() / tp, n, td, n > 1 ? (n - 1) / td : 0.0);
    } else if (a.cmd == "chat") {
        Gen gen(eng, tok, a);
        std::string line;
        char lb[65536];
        bool first = true;
        while (true) {
            fprintf(stderr, "\n> ");
            if (!fgets(lb, sizeof lb, stdin)) break;
            line = lb;
            if (!line.empty() && line.back() == '\n') line.pop_back();
            if (line.empty()) continue;
            std::string p = (first ? "" : "\n") + chat_prompt(line, a.think);
            first = false;
            std::vector<int> toks = encode(p, true);
            if (eng.pos() + (int)toks.size() + a.n + 2 > eng.max_ctx()) {
                fprintf(stderr, "[context full: starting a new conversation]\n");
                eng.reset();
                toks = encode(chat_prompt(line, a.think), true);
            }
            double tp, td;
            int n = gen.run(toks, a.n, &tp, &td);
            // feed the end-of-turn token so the history stays consistent
            eng.step(ik_tok_find(tok, "<|im_end|>"), nullptr);
            eng.idle();
            fprintf(stderr, "\n[%d tok, %.2f tok/s]", n, n > 1 ? (n - 1) / td : 0.0);
        }
    } else if (a.cmd == "serve") {
        ik_serve_opts so = {};
        so.host = a.host.c_str();
        so.port = a.port;
        so.ctx = a.ctx;
        so.think = a.think;
        so.max_tokens = a.n > 0 && a.n != 256 ? a.n : 4096;
        so.slots = 1;
        so.model_name = "qwen3.5-35b-a3b";
        return ik_serve(ik_engine_wrap(&eng), tok, &so);
    } else if (a.cmd == "cmp") {
        // batched vs token-by-token prefill: logits of the last prompt token
        std::string text = a.file.empty() ? a.prompt : read_file(a.file);
        std::vector<int> toks = encode(text, false);
        if ((int)toks.size() > a.ctx - 8) toks.resize(a.ctx - 8);
        std::vector<float> la(eng.vocab()), lb(eng.vocab());
        double t0 = now_s();
        int aa = eng.prefill(toks.data(), (int)toks.size(), la.data());
        double t1 = now_s();
        eng.reset();
        setenv("QE_NO_BATCH", "1", 1);
        int ab = eng.prefill(toks.data(), (int)toks.size(), lb.data());
        double t2 = now_s();
        unsetenv("QE_NO_BATCH");
        double md = 0, mx = 0;
        for (int i = 0; i < eng.vocab(); i++) { md = std::max(md, (double)fabs(la[i] - lb[i])); mx = std::max(mx, (double)fabs(lb[i])); }
        printf("%zu tokens: argmax batched %d / sequential %d, max |logit diff| %.4f (max |logit| %.2f); batched %.2f s, sequential %.2f s\n",
               toks.size(), aa, ab, md, mx, t1 - t0, t2 - t1);
        eng.reset();
        std::vector<float> lc(eng.vocab());
        eng.prefill(toks.data(), (int)toks.size(), lc.data());
        double md2 = 0;
        for (int i = 0; i < eng.vocab(); i++) md2 = std::max(md2, (double)fabs(la[i] - lc[i]));
        printf("batched run 1 vs batched run 2 (atomic-add order only): max |logit diff| %.4f\n", md2);
    } else if (a.cmd == "ppl" || a.cmd == "profile") {
        if (a.file.empty()) { fprintf(stderr, "need -f FILE\n"); return 1; }
        std::string text = read_file(a.file);
        std::vector<int> toks = encode(text, a.cmd == "profile");
        // llama-perplexity protocol: independent chunks of `chunk` tokens, the
        // second half of each chunk is scored
        int chunk = a.cmd == "ppl" ? a.chunk : (int)toks.size();
        int nchunks = std::max(1, (int)toks.size() / chunk);
        if (a.n > 0 && a.cmd == "ppl" && a.n < nchunks) nchunks = a.n;
        int n = a.cmd == "ppl" ? nchunks * chunk : std::min<int>((int)toks.size(), a.ctx);
        std::vector<float> lg(eng.vocab());
        double nll = 0;
        int cnt = 0, top1 = 0;
        double t0 = now_s();
        for (int i = 0; i < n - 1; i++) {
            if (a.cmd == "ppl" && i % chunk == 0) eng.reset();
            if (a.cmd == "ppl" && i % chunk == chunk - 1) { continue; }
            bool need = a.cmd == "ppl" && (i % chunk) >= chunk / 2;
            int am = eng.step(toks[i], need ? lg.data() : nullptr);
            if (need) {
                double mx = lg[0];
                for (float v : lg) mx = std::max(mx, (double)v);
                double s = 0;
                for (float v : lg) s += exp(v - mx);
                nll += -(lg[toks[i + 1]] - mx - log(s));
                cnt++;
                top1 += am == toks[i + 1];
            }
            if (a.cmd == "ppl" && i % chunk == chunk - 2) fprintf(stderr, "[%d]%.4f,", i / chunk + 1, exp(nll / cnt));
            else if (a.cmd != "ppl" && (i + 1) % 256 == 0) fprintf(stderr, "  %d/%d tokens (%.1f tok/s)%s", i + 1, n, (i + 1) / (now_s() - t0), "\r");
        }
        fprintf(stderr, "\n");
        if (a.cmd == "ppl")
            printf("tokens %d  perplexity %.4f  top-1 %.1f%%  (%.1f tok/s)\n", cnt, exp(nll / cnt), 100.0 * top1 / cnt, cnt / (now_s() - t0));
        else {
            std::string out = a.out.empty() ? exe_dir() + "/qwen35.prof" : a.out;
            if (!eng.save_profile(out)) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
            fprintf(stderr, "expert profile over %d tokens written to %s\n", n, out.c_str());
        }
    } else {
        usage();
        return 1;
    }
    return 0;
}
