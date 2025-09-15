#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

typedef struct {
    double x;
    double y;
    int cluster_id;
} Point;

double manhattan_distance(Point a, Point b) {
    return fabs(a.x - b.x) + fabs(a.y - b.y); // common in k-medoids
}

void assign_clusters(Point *data_points, int num_points, Point *medoids, int k) { // k -> number of medoids .
    for (int i = 0; i < num_points; i++) {
        double min_dist = DBL_MAX;
        int cluster = 0;
        for (int j = 0; j < k; j++) {
            double dist = manhattan_distance(data_points[i], medoids[j]);
            if (dist < min_dist) {
                min_dist = dist;
                cluster = j;
            }
        }
        data_points[i].cluster_id = cluster;
    }
}

double total_cost(Point *data_points, int num_points, Point *medoids, int k) {
    double cost = 0;
    for (int i = 0; i < num_points; i++) {
        cost += manhattan_distance(data_points[i], medoids[data_points[i].cluster_id]);
    }
    return cost;
}

void k_medoids(Point *data_points, int num_points, int k, int max_iterations) {
    Point medoids[k];
    for (int i = 0; i < k; i++) medoids[i] = data_points[i]; // randomly marked first k points as medoids 

    assign_clusters(data_points, num_points, medoids, k);
    double best_cost = total_cost(data_points, num_points, medoids, k);

    for (int iter = 0; iter < max_iterations; iter++) {
        int improved = 0;
        for (int i = 0; i < num_points; i++) {
            for (int m = 0; m < k; m++) {
                Point old_medoid = medoids[m];
                medoids[m] = data_points[i];
                assign_clusters(data_points, num_points, medoids, k);
                double new_cost = total_cost(data_points, num_points, medoids, k);

                if (new_cost < best_cost) {
                    best_cost = new_cost;
                    improved = 1;
                } else {
                    medoids[m] = old_medoid;
                }
            }
        }
        if (!improved) break;
    }

    printf("Final Medoids:\n");
    for (int m = 0; m < k; m++) {
        printf("Medoid %d: (%.2f, %.2f)\n", m, medoids[m].x, medoids[m].y);
    }

    printf("\nCluster assignments:\n");
    for (int i = 0; i < num_points; i++) {
        printf("Point (%.2f, %.2f) -> Cluster %d\n", data_points[i].x, data_points[i].y, data_points[i].cluster_id);
    }
}

int main() {
    Point data_points[] = {
        {1.0, 2.0, 0}, {1.5, 1.8, 0}, {5.0, 8.0, 0},
        {8.0, 8.0, 0}, {1.0, 0.6, 0}, {9.0, 11.0, 0},
        {8.0, 2.0, 0}, {10.0, 2.0, 0}
    };
    int num_points = sizeof(data_points) / sizeof(data_points[0]);
    int k = 2;
    int max_iterations = 100;

    k_medoids(data_points, num_points, k, max_iterations);
    return 0;
}
