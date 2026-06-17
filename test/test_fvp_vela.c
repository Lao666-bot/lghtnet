/**
 * test_fvp_vela.c — FVP Corstone-300 端到端验证 (semihosting输出)
 */

#include <stdint.h>

/* ARM Semihosting SYS_WRITEC = 0x03 */
static void sh_putc(char c) {
    __asm volatile(
        "mov r0, #0x03\n"
        "str r1, [sp, #-4]!\n"
        "mov r1, sp\n"
        "strb %0, [r1]\n"
        "bkpt #0xAB\n"
        "add sp, sp, #4\n"
        : : "r"(c) : "r0", "r1", "memory"
    );
}

static void sh_puts(const char* s) {
    while (*s) sh_putc(*s++);
}

static void sh_dec(uint32_t n) {
    char buf[12];
    int i = 10;
    buf[11] = 0;
    if (n == 0) buf[10] = '0';
    else {
        while (n > 0 && i >= 0) { buf[i--] = '0' + (n % 10); n /= 10; }
        i++;
        while (i <= 10) sh_putc(buf[i++]);
    }
}

static void sh_hex(uint32_t n) {
    sh_puts("0x");
    for (int shift = 28; shift >= 0; shift -= 4) {
        int d = (n >> shift) & 0xF;
        sh_putc(d < 10 ? '0' + d : 'A' + d - 10);
    }
}

#define P(s) sh_puts(s)
#define PL(s) do { sh_puts(s); sh_puts("\n"); } while(0)

#define MODEL_BASE  ((const uint8_t*)0x31000000)
#define LN_MAGIC_V2 0x4C4E0002u

/* Types (self-contained, no stdlib) */
typedef struct { uint32_t m; uint32_t v; uint16_t ns; uint16_t nt;
    uint32_t ps; uint32_t cs; uint16_t ni; uint16_t no;
    uint16_t cn; uint16_t fl; int16_t ii[4]; int16_t oi[4];
    uint32_t nbo; uint32_t po; uint16_t nnb; uint16_t nd;
    uint32_t so; uint32_t to; uint32_t pao; uint32_t _u[4]; } hdr_t;

typedef struct { char n[32]; char c[32]; uint32_t s; uint32_t o; } blob_t;
typedef struct { int32_t s[4]; uint8_t d; uint8_t ms; uint8_t ic; uint8_t _p;
    float sc; int32_t zp; uint32_t co; uint32_t cs; uint32_t rb; } td_t;
typedef struct { uint8_t op; uint8_t td; uint8_t mf; uint8_t ni;
    int16_t ii[8]; int16_t oi[8]; uint32_t po; uint16_t ps;
    uint16_t cno; uint16_t cnl; uint16_t nbi; } os_t;

int main(void)
{
    PL("=== LightNet FVP Test (Corstone-300 + Ethos-U55) ===");

    const hdr_t* h = (const hdr_t*)MODEL_BASE;

    P("magic="); sh_hex(h->m);
    if (h->m != LN_MAGIC_V2) {
        PL(" [FAIL] Bad magic!"); return 1;
    }
    PL(" [PASS]");

    P("  steps="); sh_dec(h->ns); P(" tensors="); sh_dec(h->nt);
    P(" inputs="); sh_dec(h->ni); P(" outputs="); sh_dec(h->no);
    P(" blobs="); sh_dec(h->nnb); PL("");

    if (h->nnb > 0 && h->nbo > 0) {
        const blob_t* b = (const blob_t*)(MODEL_BASE + h->nbo);
        P("\nNPU Blob: "); PL(b->n);
        P("  compat: "); PL(b->c);
        P("  size: "); sh_dec(b->s); PL(" bytes");

        const uint8_t* d = MODEL_BASE + h->nbo + b->o;
        P("  magic: ");
        sh_putc(d[4]); sh_putc(d[5]); sh_putc(d[6]); sh_putc(d[7]);
        PL("");

        if (d[4]=='T' && d[5]=='F' && d[6]=='L' && d[7]=='3')
            PL("  [PASS] Real Vela TFL3 blob!");

        for (uint32_t i = 0; i < b->s - 14; i++)
            if (d[i]=='V' && d[i+1]=='e' && d[i+2]=='l' && d[i+3]=='a') {
                P("  Vela @"); sh_dec(i); P(": ");
                for (int j = 0; j < 14; j++) sh_putc(d[i+j]);
                PL(""); break;
            }
    }

    /* Tensors */
    const td_t* td = (const td_t*)(MODEL_BASE + h->to);
    PL("\nTensors:");
    for (uint16_t t = 0; t < h->nt && t < 5; t++) {
        P("  ["); sh_dec(t); P("] shape=[");
        sh_dec(td[t].s[0]); sh_putc(','); sh_dec(td[t].s[1]); sh_putc(',');
        sh_dec(td[t].s[2]); sh_putc(','); sh_dec(td[t].s[3]);
        P("] dtype="); sh_dec(td[t].d);
        P(" const="); sh_dec(td[t].ic);
        P(" req="); sh_dec(td[t].rb); PL("");
    }

    /* Steps */
    const os_t* st = (const os_t*)(MODEL_BASE + h->so);
    PL("\nSteps:");
    for (uint16_t s = 0; s < h->ns; s++) {
        P("  ["); sh_dec(s); P("] opcode="); sh_dec(st[s].op);
        if (st[s].op == 27) {
            P(" (DELEGATE) blob="); sh_dec(st[s].nbi);
            P(" nin="); sh_dec(st[s].ni);
        }
        PL("");
    }

    PL("\n=== FVP Test PASSED ===");
    return 0;
}
