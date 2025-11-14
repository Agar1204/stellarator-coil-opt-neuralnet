import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from simsopt.geo import CurveXYZFourier, CurveLength
import random
from torch.utils.data import TensorDataset, DataLoader


MAX_ORDER = 10
MAX_DOFS = 3 * (2 * MAX_ORDER + 1)
PATH = "saved_model.pt"


# Create a Model Class that inherits nn.Module
class Model(nn.Module):
  def __init__(self):
    super().__init__() 
    self.fc1 = nn.Linear(MAX_DOFS, 128)
    self.fc2 = nn.Linear(128, 64)
    self.fc3 = nn.Linear(64, 32)
    self.fc4 = nn.Linear(32, 16)
    self.out = nn.Linear(16, 1)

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

        # Degrees of freedom: For each of 3 coordinates there are 2 * order cosine/sine terms and one constant term. 
        num_dofs = 3 * (2 * order + 1)

        initial_coefficients = []
        # Implemented harmonic scaling to prioritize earlier coefficients
        for n in range(2 * order + 1):
            if n <= 1:
                scale = 2.0 
            else:
                scale = 2.0 / n 
            
            # Generate 3 coefficients (x, y, z) for this harmonic
            for coord in range(3):
                coeff = (np.random.rand() - 0.5) * 2.0 * scale
                initial_coefficients.append(coeff)

        # Pad end of vector with random coefficients with zeroes
        initial_coefficients = np.array(initial_coefficients)
        coefficients = np.pad(initial_coefficients, (0, MAX_DOFS - num_dofs), 'constant', constant_values=(0, 0))

        # Generate curve
        curve = CurveXYZFourier(quadpoints=100, order=order)
        curve.x = initial_coefficients

        # Calculate curve's arc length
        curve_len = CurveLength(curve)
        length = curve_len.J()

        # Add coefficients and length to inputs and labels
        inputs.append(coefficients)
        labels.append(float(length))
    return inputs, labels

def train_model(inputs, labels):
   # Load model, split data into training and testing sets
   model = Model()

   # Create a dataset (for mini-batching)
   X = torch.tensor(np.array(inputs), dtype=torch.float32)
   Y = torch.tensor(np.array(labels), dtype=torch.float32)

   dataset = TensorDataset(X, Y)

   # Create dataloaders that automatically batches, shuffles and iterates through dataset
   loader = DataLoader(dataset, batch_size=256, shuffle=True)

   criterion = nn.MSELoss()
   optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

   for epoch in range(10):
        model.train() # Set model to training mode
        epoch_loss = 0
        for batch_x, batch_y in loader:
            # Forward pass
            Y_Pred = model.forward(batch_x)
            output = Y_Pred.squeeze()
            loss = criterion(output, batch_y)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(loader)
        print(f'Epoch {epoch+1}, Loss: {avg_loss}')
   torch.save(model.state_dict(), PATH)

if __name__ == "__main__":
    print("Generating data...")
    inputs, labels = generate_data(5000000)
    print("Training model...")
    train_model(inputs, labels)
    print(f'Model saved to: {PATH}')
