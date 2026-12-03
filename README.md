# Developing a Neural Network Regression Model

## AIM
To develop a neural network regression model for the given dataset.

## THEORY
Regression problems involve predicting a continuous output variable based on input features. Traditional linear regression models often struggle with complex patterns in data. Neural networks, specifically feedforward neural networks, can capture these complex relationships by using multiple layers of neurons and activation functions. In this experiment, a neural network model is introduced with a single linear layer that learns the parameters weight and bias using gradient descent.

## Neural Network Model

<img width="867" height="877" alt="Screenshot 2026-11-16 175536" src="https://github.com/user-attachments/assets/14a1280b-fcf3-4e79-9b17-a95322d7068c" />

## DESIGN STEPS
### STEP 1: Generate Dataset

Create input values  from 1 to 50 and add random noise to introduce variations in output values .

### STEP 2: Initialize the Neural Network Model

Define a simple linear regression model using torch.nn.Linear() and initialize weights and bias values randomly.

### STEP 3: Define Loss Function and Optimizer

Use Mean Squared Error (MSE) as the loss function and optimize using Stochastic Gradient Descent (SGD) with a learning rate of 0.001.

### STEP 4: Train the Model

Run the training process for 100 epochs, compute loss, update weights and bias using backpropagation.

### STEP 5: Plot the Loss Curve

Track the loss function values across epochs to visualize convergence.

### STEP 6: Visualize the Best-Fit Line

Plot the original dataset along with the learned linear model.

### STEP 7: Make Predictions

Use the trained model to predict  for a new input value .

## PROGRAM
### Name:S.NITHYASRI
### Register Number:212225040289

```
class NeuralNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(1, 8)
        self.fc2 = nn.Linear(8, 10)
        self.fc3 = nn.Linear(10, 1)

        self.relu = nn.ReLU()
        self.history = {'loss': []}

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def train_model(ai_brain, X_train, y_train, criterion, optimizer, epochs=2000):
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss=criterion(ai_brain(X_train),y_train)
        loss.backward()
        optimizer.step()


        ai_brain.history['loss'].append(loss.item())
        if epoch % 200 == 0:
            print(f'Epoch [{epoch}/{epochs}], Loss: {loss.item():.6f}')


```

### Dataset Information

<img width="312" height="357" alt="image" src="https://github.com/user-attachments/assets/a02f61a5-559c-4d9a-9983-e604205c753a" />

### OUTPUT
<img width="446" height="287" alt="image" src="https://github.com/user-attachments/assets/d8a31b47-9d16-41ee-b06b-f921896fff38" />

Training Loss Vs Iteration Plot
<img width="897" height="701" alt="image" src="https://github.com/user-attachments/assets/50262de1-b974-4f01-a62a-4fbdf751c729" />

### New Sample Data Prediction
<img width="512" height="40" alt="image" src="https://github.com/user-attachments/assets/a2ae4fec-714d-40df-8d08-2b4d496dc284" />


## RESULT
Thus, a neural network regression model was successfully developed and trained using PyTorch.
