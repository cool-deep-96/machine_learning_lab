#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// Simple linear regression for one feature (y = a*x + b)
void linear_regression(double *x, double *y, int n, double *a, double *b) {
    double sum_x = 0, sum_y = 0, sum_xy = 0, sum_x2 = 0;
    for (int i = 0; i < n; i++) {
        sum_x += x[i];
        sum_y += y[i];
        sum_xy += x[i] * y[i];
        sum_x2 += x[i] * x[i];
    }
    *a = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x);
    *b = (sum_y - (*a) * sum_x) / n;
}

int main() {
    // Example data: replace with your own or read from file
    double x[] = {1, 2, 4, 3, 5};
    double y[] = {1, 3, 3, 2, 5};
    int n = sizeof(x) / sizeof(x[0]);

    double a, b;
    linear_regression(x, y, n, &a, &b);

    printf("Linear Regression Model: y = %.4fx + %.4f\n", a, b);

    // Predict and show mean deviation
    double mean_deviation = 0;
    for (int i = 0; i < n; i++) {
        double y_pred = a * x[i] + b;
        mean_deviation += fabs(y[i] - y_pred);
        printf("Actual: %.2f, Predicted: %.2f\n", y[i], y_pred);
    }
    mean_deviation /= n;
    printf("Mean Deviation: %.4f\n", mean_deviation);

    return 0;
}