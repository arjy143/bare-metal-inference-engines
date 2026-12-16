// Prints the server's rendering of a chat request read from stdin.
#include <stdio.h>
#include <stdlib.h>
char *ik_debug_render(const char *json);
int main(void) {
    static char buf[1 << 20];
    size_t n = fread(buf, 1, sizeof buf - 1, stdin);
    buf[n] = 0;
    char *r = ik_debug_render(buf);
    fputs(r, stdout);
    return 0;
}
