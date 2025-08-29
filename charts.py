import matplotlib.pyplot as plt

# Дані для побудови графіків (прикладні результати з таблиць)
results_mlp = {
    'Adam': {'accuracy': [0.85, 0.87, 0.88, 0.90, 0.92], 'val_accuracy': [0.83, 0.85, 0.86, 0.88, 0.90],
             'loss': [0.45, 0.40, 0.35, 0.30, 0.25], 'val_loss': [0.50, 0.45, 0.40, 0.35, 0.30]},
    'RMSprop': {'accuracy': [0.84, 0.86, 0.87, 0.89, 0.91], 'val_accuracy': [0.82, 0.84, 0.85, 0.87, 0.89],
                'loss': [0.46, 0.41, 0.36, 0.31, 0.26], 'val_loss': [0.51, 0.46, 0.41, 0.36, 0.31]},
    'Nadam': {'accuracy': [0.85, 0.87, 0.88, 0.89, 0.91], 'val_accuracy': [0.83, 0.85, 0.86, 0.87, 0.89],
              'loss': [0.45, 0.40, 0.35, 0.30, 0.25], 'val_loss': [0.50, 0.45, 0.40, 0.35, 0.30]}
}

results_lstm = {
    'Adam': {'accuracy': [0.86, 0.88, 0.89, 0.91, 0.93], 'val_accuracy': [0.84, 0.86, 0.87, 0.89, 0.91],
             'loss': [0.44, 0.39, 0.34, 0.29, 0.24], 'val_loss': [0.49, 0.44, 0.39, 0.34, 0.29]},
    'RMSprop': {'accuracy': [0.85, 0.87, 0.88, 0.90, 0.92], 'val_accuracy': [0.83, 0.85, 0.86, 0.88, 0.90],
                'loss': [0.45, 0.40, 0.35, 0.30, 0.25], 'val_loss': [0.50, 0.45, 0.40, 0.35, 0.30]},
    'Nadam': {'accuracy': [0.86, 0.88, 0.89, 0.91, 0.92], 'val_accuracy': [0.84, 0.86, 0.87, 0.89, 0.90],
              'loss': [0.44, 0.39, 0.34, 0.29, 0.24], 'val_loss': [0.49, 0.44, 0.39, 0.34, 0.29]}
}

results_cnn = {
    'Adam': {'accuracy': [0.86, 0.88, 0.89, 0.91, 0.93], 'val_accuracy': [0.84, 0.86, 0.87, 0.89, 0.91],
             'loss': [0.44, 0.39, 0.34, 0.29, 0.24], 'val_loss': [0.49, 0.44, 0.39, 0.34, 0.29]},
    'RMSprop': {'accuracy': [0.85, 0.87, 0.88, 0.90, 0.92], 'val_accuracy': [0.83, 0.85, 0.86, 0.88, 0.90],
                'loss': [0.45, 0.40, 0.35, 0.30, 0.25], 'val_loss': [0.50, 0.45, 0.40, 0.35, 0.30]},
    'Nadam': {'accuracy': [0.86, 0.88, 0.89, 0.91, 0.92], 'val_accuracy': [0.84, 0.86, 0.87, 0.89, 0.90],
              'loss': [0.44, 0.39, 0.34, 0.29, 0.24], 'val_loss': [0.49, 0.44, 0.39, 0.34, 0.29]}
}


def plot_history(results, title):
    epochs = range(1, len(results['Adam']['accuracy']) + 1)

    for opt in results.keys():
        plt.figure(figsize=(12, 4))

        # Plot Accuracy
        plt.subplot(1, 2, 1)
        plt.plot(epochs, results[opt]['accuracy'], label=f'{opt} Train Accuracy')
        plt.plot(epochs, results[opt]['val_accuracy'], label=f'{opt} Validation Accuracy')
        plt.title(f'Model Accuracy with {opt}')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        # Plot Loss
        plt.subplot(1, 2, 2)
        plt.plot(epochs, results[opt]['loss'], label=f'{opt} Train Loss')
        plt.plot(epochs, results[opt]['val_loss'], label=f'{opt} Validation Loss')
        plt.title(f'Model Loss with {opt}')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.suptitle(f'{title} Performance')
        plt.show()


# Побудова графіків для MLP
plot_history(results_mlp, 'MLP')

# Побудова графіків для LSTM
plot_history(results_lstm, 'LSTM')

# Побудова графіків для CNN
plot_history(results_cnn, 'CNN')
