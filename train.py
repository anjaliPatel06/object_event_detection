import torch
import numpy as np
from model import EventModel
from sklearn.model_selection import train_test_split

# =========================
# LOAD DATA
# =========================
X = np.load("data/X.npy")
y = np.load("data/y.npy")

# split data
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# convert to tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.long)

# =========================
# MODEL
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EventModel().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
class_counts = [11271, 1517, 5091]

weights = torch.tensor([
    1/class_counts[0],
    1/class_counts[1],
    1/class_counts[2]
], dtype=torch.float32)

loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))


# =========================
# TRAIN LOOP
# =========================
batch_size = 32
epochs = 30

for epoch in range(epochs):
    model.train()

    perm = torch.randperm(X_train.size(0))

    total_loss = 0

    for i in range(0, X_train.size(0), batch_size):
        idx = perm[i:i+batch_size]

        batch_X = X_train[idx].to(device)
        batch_y = y_train[idx].to(device)

        out = model(batch_X)
        loss = loss_fn(out, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # =========================
    # VALIDATION
    # =========================
    model.eval()
    with torch.no_grad():
        val_out = model(X_val.to(device))
        val_pred = torch.argmax(val_out, dim=1)
        val_acc = (val_pred == y_val.to(device)).float().mean()

    print(f"Epoch {epoch}, Loss: {total_loss:.4f}, Val Acc: {val_acc:.4f}")

# =========================
# SAVE MODEL
# =========================
torch.save(model.state_dict(), "event_model.pth")
print("Model saved!")