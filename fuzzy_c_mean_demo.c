#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define N 6         // number of data points (example)
#define D 2         // dimensions
#define C 2         // number of clusters
#define M 2.0       // fuzziness parameter
#define MAX_ITER 100
#define EPS 1e-5

double data[N][D] = {
    {1.0, 2.0}, {1.5, 1.8}, {5.0, 8.0},
    {8.0, 8.0}, {1.0, 0.6}, {9.0, 11.0}
};

double U[N][C];         // membership matrix
double centers[C][D];   // cluster centers

// Randomly initialize membership matrix
void init_membership() {
    srand(time(NULL));
    for (int i = 0; i < N; i++) {
        double sum = 0.0;
        for (int j = 0; j < C; j++) {
            U[i][j] = (double) rand() / RAND_MAX;
            sum += U[i][j];
        }
        // Normalize
        for (int j = 0; j < C; j++) {
            U[i][j] /= sum;
        }
    }
}

// Calculate cluster centers
void update_centers() {
    for (int j = 0; j < C; j++) {
        double numerator[D] = {0};
        double denominator = 0.0;

        for (int i = 0; i < N; i++) {
            double u_ij_m = pow(U[i][j], M);
            for (int d = 0; d < D; d++) {
                numerator[d] += u_ij_m * data[i][d];
            }
            denominator += u_ij_m;
        }

        for (int d = 0; d < D; d++) {
            centers[j][d] = numerator[d] / denominator;
        }
    }
}

// Euclidean distance
double distance(double *x, double *y) {
    double sum = 0.0;
    for (int d = 0; d < D; d++) {
        sum += (x[d] - y[d]) * (x[d] - y[d]);
    }
    return sqrt(sum);
}

// Update membership values
void update_membership() {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < C; j++) {
            double denom = 0.0;
            double dist_ij = distance(data[i], centers[j]);
            if (dist_ij == 0) {
                U[i][j] = 1.0;
                continue;
            }
            for (int k = 0; k < C; k++) {
                double dist_ik = distance(data[i], centers[k]);
                if (dist_ik == 0) dist_ik = 1e-10;
                denom += pow(dist_ij / dist_ik, 2.0 / (M - 1));
            }
            U[i][j] = 1.0 / denom;
        }
    }
}

int main() {
    init_membership();

    for (int iter = 0; iter < MAX_ITER; iter++) {
        update_centers();
        update_membership();
    }

    printf("Cluster centers:\n");
    for (int j = 0; j < C; j++) {
        printf("Center %d: ", j);
        for (int d = 0; d < D; d++) {
            printf("%f ", centers[j][d]);
        }
        printf("\n");
    }

    printf("\nFinal membership matrix:\n");
    for (int i = 0; i < N; i++) {
        printf("Point %d: ", i);
        for (int j = 0; j < C; j++) {
            printf("%f ", U[i][j]);
        }
        printf("\n");
    }

    return 0;
}
