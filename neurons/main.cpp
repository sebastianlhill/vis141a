#include <cstdio>
#include <cstdint>
#include <vector>

int main(int argc, char ** argv) {
    const char * path = (argc > 1) ? argv[1] : "logits.bin";

    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }

    // ---- header: magic, count, n_vocab ----
    uint32_t magic = 0;
    int64_t  count = 0;
    int32_t  n_vocab = 0;

    if (fread(&magic, sizeof(magic), 1, f) != 1) {
        fprintf(stderr, "failed to read magic\n");
        fclose(f);
        return 1;
    }
    if (magic != 0x4C4F4753) { // "LOGS"
        fprintf(stderr, "bad magic: 0x%08X\n", magic);
        fclose(f);
        return 1;
    }
    if (fread(&count, sizeof(count), 1, f) != 1) {
        fprintf(stderr, "failed to read count\n");
        fclose(f);
        return 1;
    }
    if (fread(&n_vocab, sizeof(n_vocab), 1, f) != 1) {
        fprintf(stderr, "failed to read n_vocab\n");
        fclose(f);
        return 1;
    }

    // ---- payload ----
    std::vector<float> logits(count);
    if (fread(logits.data(), sizeof(float), (size_t)count, f) != (size_t)count) {
        fprintf(stderr, "failed to read %lld floats\n", (long long)count);
        fclose(f);
        return 1;
    }
    fclose(f);

    printf("loaded %s: count=%lld n_vocab=%d\n",
           path, (long long)count, n_vocab);

    // ---- print first 10 ----
    int n_show = (count < 10) ? (int)count : 10;
    for (int i = 0; i < n_show; i++) {
        printf("logit[%d] = %.6f\n", i, logits[i]);
    }

    return 0;
}
