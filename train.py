import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from simsopt.geo import CurveXYZFourier, CurveLength, MeanSquaredCurvature
import random
from torch.utils.data import TensorDataset, DataLoader
import os


MAX_ORDER = 10
MAX_DOFS = 3 * (2 * MAX_ORDER + 1)
MODEL_PATH = "saved_model.pt"
DATA_PATH = "saved_data.npz"
STATS_PATH = "scaling_stats.npz"


# Create a Model Class that inherits nn.Module. This neural network predicts coil length and mean squared curvature. 
class Model(nn.Module):
  def __init__(self):
    super().__init__() 
    self.fc1 = nn.Linear(MAX_DOFS, 512) 
    self.fc2 = nn.Linear(512, 512)     
    self.fc3 = nn.Linear(512, 512)
    self.fc4 = nn.Linear(512, 256)
    self.out = nn.Linear(256, 2)

  def forward(self, x):
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    x = F.relu(self.fc3(x))
    x = F.relu(self.fc4(x))
    x = self.out(x)

    return x

def generate_data(samples=100000):
    inputs, labels = [], []
    for i in range(samples):
        order = random.randint(1, 10)

        # Degrees of freedom: For each (x, y, z) coordinate there are 2 * order cosine/sine terms and one constant term. 
        num_dofs = 3 * (2 * order + 1)

        initial_coefficients = []
        for coord in range(3):
            # Constant term
            initial_coefficients.append((np.random.rand() - 0.5) * 2.0 * 2.0)
            for n in range(1, order+1):
                    # Implemented harmonic scaling to prioritize earlier coefficients
                    scale = 2.0 / n
                     # Sine term
                    initial_coefficients.append((np.random.rand() - 0.5) * 2.0 * scale)
                    # Cosine term
                    initial_coefficients.append((np.random.rand() - 0.5) * 2.0 * scale)

        # Pad end of vector with random coefficients with zeroes
        initial_coefficients = np.array(initial_coefficients)
        coefficients = np.pad(initial_coefficients, (0, MAX_DOFS - num_dofs), 'constant', constant_values=(0, 0))

        # Generate coil
        curve = CurveXYZFourier(quadpoints=100, order=order)
        curve.x = initial_coefficients

        # Calculate coil's total length
        length = CurveLength(curve).J()
        
        #Calculate mean squared curvature
        msc = MeanSquaredCurvature(curve).J()

        # Add coefficients and length to inputs and labels
        inputs.append(coefficients)
        labels.append((float(length), float(msc)))

    # Save data to .npz file, so we don't need to generate new data every training cycle.
    # Converting to numpy arrays for easy compression
    inputs_array = np.array(inputs, dtype=np.float32)
    labels_array = np.array(labels, dtype=np.float32) 
    scaled_inputs_array, scaled_labels_array = scale_data(inputs_array, labels_array)
    np.savez(DATA_PATH, inputs=scaled_inputs_array, labels=scaled_labels_array) 
    return inputs_array, scaled_labels_array

def scale_data(inputs, labels):
    """ Since length will always be much larger than mean squared curvature, the optimizer would heavily prioritize 
        minimizing the length's loss. This is because length's loss function would dominate msc's loss function. 
        To ensure the model prioritizes both equally, we will scale length and msc to their respective z-scores and train 
        the model. When testing, we can unscale to generate true prediction. We also remove outliers, as garbage coils 
        can have msc values much larger (often over 1000x) than realistic coils."""
    
    mean_len = np.mean(labels[:, 0])
    std_len = np.std(labels[:, 0])

    msc_values = labels[:, 1]
    upper = np.percentile(msc_values, 95)
    clipped_msc = np.clip(msc_values, 0, upper)

    mean_msc = np.mean(clipped_msc)
    std_msc = np.std(clipped_msc)

    scaled_labels = labels.copy()
    scaled_labels[:, 0] = (labels[:, 0] - mean_len) / std_len
    scaled_labels[:, 1] = (clipped_msc - mean_msc) / std_msc

    mean_inputs = np.mean(inputs, axis=0)
    std_inputs = np.std(inputs, axis=0)
    std_inputs[std_inputs == 0] = 1.0
    scaled_inputs = (inputs - mean_inputs) / std_inputs
    np.savez(STATS_PATH, mean_len=mean_len, std_len=std_len, mean_msc=mean_msc, std_msc=std_msc, mean_inputs = mean_inputs, std_inputs = std_inputs)
    return scaled_inputs, scaled_labels

def train_model(inputs, labels):
   # Load model, split data into training and testing sets
   model = Model()

   # Create a dataset (for mini-batching)
   X = torch.tensor(np.array(inputs), dtype=torch.float32)
   Y = torch.tensor(np.array(labels), dtype=torch.float32)

   dataset = TensorDataset(X, Y)

   # Create dataloaders that automatically batches, shuffles and iterates through dataset
   loader = DataLoader(dataset, batch_size=16384, shuffle=True)

   criterion = nn.MSELoss()
   optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

   for epoch in range(10):
        model.train() # Set model to training mode
        epoch_loss = 0
        epoch_loss_len = 0
        epoch_loss_msc = 0
        for batch_x, batch_y in loader:
            # Forward pass
            Y_Pred = model.forward(batch_x)
            loss_len = criterion(Y_Pred[:, 0], batch_y[:, 0])
            loss_msc = criterion(Y_Pred[:, 1], batch_y[:, 1])
            loss = loss_len + (20.0 * loss_msc)

            # 2. Apply a scalar multiplier to the harder task (predicting curvature)
            # total_loss = loss_len + (20.0 * loss_msc)              
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss
            epoch_loss_len += loss_len
            epoch_loss_msc += loss_msc   
        avg_loss = epoch_loss / len(loader)
        print(epoch_loss_len / len(loader))
        print(epoch_loss_msc / len(loader))
        print(f'Epoch {epoch+1}, Loss: {avg_loss}')

   torch.save(model.state_dict(), MODEL_PATH)

if __name__ == "__main__":
    # If datafile exists, load data from it. Otherwise, generate it. 
    current_directory = os.getcwd()
    files = os.listdir(current_directory)
    if DATA_PATH not in files:
        print("Generating data...")
        inputs, labels = generate_data(5000000)
    else:
        print("Fetching data...")
        data = np.load(DATA_PATH)
        inputs = data["inputs"]
        labels = data["labels"]
    print("Training model...")
    train_model(inputs, labels)
    print(f'Model saved to: {MODEL_PATH}')