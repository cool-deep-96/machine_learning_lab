#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define EPOCHS 1000
#define LEARNING_RATE 0.01

double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

void train(double X[][3], int y[], int rows, int cols, double weights[]) {
    for (int i = 0; i < cols; i++) {
        weights[i] = 0.0; 
    }

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        for (int i = 0; i < rows; i++) {

            double z = 0.0;
            for (int j = 0; j < cols; j++) {
                z += weights[j] * X[i][j];
            }
            double pred = sigmoid(z);


            for (int j = 0; j < cols; j++) {
                weights[j] += LEARNING_RATE * (y[i] - pred) * X[i][j];
            }
        }
    }
}

int predict(double x[], double weights[], int cols) {
    double z = 0.0;
    for (int i = 0; i < cols; i++) {
        z += weights[i] * x[i];
    }
    return sigmoid(z) >= 0.5 ? 1 : 0;
}

int main() {
    // Example dataset (X: 2 features + bias term, y: labels)
    // Format: X[i][0] = 1 (bias), X[i][1] = feature1, X[i][2] = feature2
    double X[6][3] = {
        {1, 2.0, 3.0},
        {1, 1.0, 2.0},
        {1, 2.0, 1.0},
        {1, 3.0, 3.0},
        {1, 4.0, 5.0},
        {1, 5.0, 4.0}
    };

    int y[6] = {0, 0, 0, 1, 1, 1};

    int rows = 6;
    int cols = 3; // bias + 2 features
    double weights[3];

    // Train model
    train(X, y, rows, cols, weights);

    // Test prediction
    double test1[3] = {1, 1.5, 2.0};
    double test2[3] = {1, 4.0, 4.5};

    printf("Prediction (1.5,2.0): %d\n", predict(test1, weights, cols));
    printf("Prediction (4.0,4.5): %d\n", predict(test2, weights, cols));

    return 0;
}
