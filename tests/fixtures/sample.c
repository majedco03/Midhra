#include <stdio.h>

int add(int a, int b);

int add(int a, int b) {
    return a + b;
}

static char *greet(const char *name) {
    return (char *)name;
}
