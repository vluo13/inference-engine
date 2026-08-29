#include <omp.h>
#include <iostream>

int main() {
    // printf("max threads available: %d\n", omp_get_max_threads());

    // #pragma omp parallel
    // {
    //     #pragma omp single
    //     printf("actually running with %d threads\n", omp_get_num_threads());
    // }

    // int hits[4][4] = {{0}};
    // #pragma omp parallel for collapse(2)
    // for (int i = 0; i < 4; ++i)
    //     for (int j = 0; j < 4; ++j)
    //         hits[i][j] = omp_get_thread_num();

    // printf("thread that computed each (i,j) tile:\n");
    // for (int i = 0; i < 4; ++i) {
    //     for (int j = 0; j < 4; ++j) printf("%2d ", hits[i][j]);
    //     printf("\n");
    // }
    // return 0;
    omp_set_num_threads(2);
    #pragma omp parallel
    {
        std::cout << "Hello" << std::endl;
        std::cout << "World" << std::endl;
    }
}