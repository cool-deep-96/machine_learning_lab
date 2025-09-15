#include <stdio.h>
#include <stdlib.h>
#include <math.h>

typedef struct {
    double x;
    double y;
    int cluster_id;
} Point;

typedef struct {
    double x;
    double y;
} Centroid;

double euclidean_distance(Point p1, Centroid c1) {
    return sqrt(pow(p1.x - c1.x, 2) + pow(p1.y - c1.y, 2));
}

void assign_clusters(Point *data_points, int num_points, Centroid *centroids, int k) {
    for (int i = 0; i < num_points; i++) {
        double min_dist = 1e9;
        int cluster = 0;
        for (int j = 0; j < k; j++) {
            double dist = euclidean_distance(data_points[i], centroids[j]);
            if (dist < min_dist) {
                min_dist = dist;
                cluster = j;
            }
        }
        data_points[i].cluster_id = cluster;
    }
}

void calculate_new_centroids(Point *data_points, int num_points, Centroid *new_centroids, int k) {
    int counts[k];
    for (int j = 0; j < k; j++) {
        new_centroids[j].x = 0;
        new_centroids[j].y = 0;
        counts[j] = 0;
    }

    for (int i = 0; i < num_points; i++) {
        int c = data_points[i].cluster_id;
        new_centroids[c].x += data_points[i].x;
        new_centroids[c].y += data_points[i].y;
        counts[c]++;
    }

    for (int j = 0; j < k; j++) {
        if (counts[j] > 0) {
            new_centroids[j].x /= counts[j];
            new_centroids[j].y /= counts[j];
        }
    }
}

int check_convergence(Centroid *centroids, Centroid *new_centroids, int k) {
    for (int j = 0; j < k; j++) {
        if (fabs(new_centroids[j].x - centroids[j].x) > 1e-4 ||
            fabs(new_centroids[j].y - centroids[j].y) > 1e-4) {
            return 0;
        }
    }
    return 1;
}

int update_centroids(Point *data_points, int num_points, Centroid *centroids, int k) {
    Centroid new_centroids[k];
    calculate_new_centroids(data_points, num_points, new_centroids, k);
    int converged = check_convergence(centroids, new_centroids, k);
    for (int j = 0; j < k; j++) centroids[j] = new_centroids[j];
    return converged;
}

void k_means(Point *data_points, int num_points, int k, int max_iterations) {
    Centroid centroids[k];
    for (int i = 0; i < k; i++) {
        centroids[i].x = data_points[i].x;
        centroids[i].y = data_points[i].y;
    }

    for (int iter = 0; iter < max_iterations; iter++) {
        assign_clusters(data_points, num_points, centroids, k);
        if (update_centroids(data_points, num_points, centroids, k)) break;
    }

    for (int i = 0; i < num_points; i++) {
        printf("Point (%.2f, %.2f) -> Cluster %d\n",
               data_points[i].x, data_points[i].y, data_points[i].cluster_id);
    }

    printf("\nFinal Centroids:\n");
    for (int j = 0; j < k; j++) {
        printf("Centroid %d: (%.2f, %.2f)\n", j, centroids[j].x, centroids[j].y);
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

    k_means(data_points, num_points, k, max_iterations);
    return 0;
}
