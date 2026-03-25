import torch
import torch.optim as optim
from utils import load_data
from model import NeuralNet
import matplotlib.pyplot as plt

# Load data
X_train, X_test, y_train, y_test = load_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# Model
model = NeuralNet()
criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

losses = []

# Training
for epoch in range(50):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

# Plot Loss Curve
plt.plot(losses)
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

# Evaluation
with torch.no_grad():
    outputs = model(X_test)
    _, predicted = torch.max(outputs, 1)

accuracy = (predicted == y_test).sum().item() / len(y_test)
print("DL Model Accuracy:", accuracy)

# Show prediction
plt.imshow(X_test[0].reshape(8, 8), cmap='gray')
plt.title(f"Predicted: {predicted[0].item()}, Actual: {y_test[0].item()}")
plt.show()
torch.save(model.state_dict(), "dl_model.pth")