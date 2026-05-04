import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

#fixed seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
 
#loading data
file = loadmat("C:\\Users\\HP\\Downloads\\Xtrain.mat")
key = [k for k in file if not k.startswith("_")][0]
data = file[key].flatten().astype(np.float32)

#split 80-20 for training-validation
train_raw = data[:int(0.8 * len(data))]
val_raw   = data[int(0.8 * len(data)):]
 
#normalization to [0, 1] range for better training stability
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_raw.reshape(-1, 1)).flatten()
val_scaled   = scaler.transform(val_raw.reshape(-1, 1)).flatten()
 
#sequence generation for one-step-ahead prediction
WINDOW_SIZE = 20
def make_sequences(series, window):
    #input-output pairs where input is a sequence of 'window' past values and output is the next value
    X = []
    y = []
    for i in range(len(series) - window):
        X.append(series[i : i + window])
        y.append(series[i + window])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
 
#dataset for training and validation
X_train, y_train = make_sequences(train_scaled, WINDOW_SIZE)
X_val,   y_val   = make_sequences(val_scaled,   WINDOW_SIZE)

#conversion to PyTorch tensors
X_train_t = torch.tensor(X_train).unsqueeze(-1)
X_val_t   = torch.tensor(X_val).unsqueeze(-1)
y_train_t = torch.tensor(y_train).unsqueeze(-1)
y_val_t   = torch.tensor(y_val).unsqueeze(-1)
 
#to manage minibatch training
#no shuffling since it's time series data
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=False)
 
#LSTM-based model
class LSTMPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=2,
                            batch_first=True, dropout=0.1)
        self.fc = nn.Linear(64, 1)
 
    def forward(self, x):
        #LSTM returns output for all time steps
        #we take the last one for prediction
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LSTMPredictor().to(device)
print(model)
 
EPOCHS = 200 #max n epochs
LR = 1e-3 #initial learning rate
PATIENCE = 20 #for early stopping if no improvement in validation loss
 
criterion = nn.MSELoss() 
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4) #L2 regularization to prevent overfitting
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5) #reduce LR if val loss plateaus for 10 epochs
 
train_losses = []
val_losses = []
best_val_loss = float('inf')
patience_counter = 0
 
for epoch in range(1, EPOCHS + 1):
    #training
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad() #clear previous gradients
        loss = criterion(model(xb), yb) #compute current batch loss
        loss.backward() #to compute gradients
        nn.utils.clip_grad_norm_(model.parameters(), 1.0) #gradient clipping to prevent exploding gradients
        optimizer.step() #update model parameters
 
    model.eval() #no dropout
    with torch.no_grad(): 
        train_loss = criterion(model(X_train_t.to(device)), y_train_t.to(device)).item()
        val_loss   = criterion(model(X_val_t.to(device)),   y_val_t.to(device)).item()
 
    scheduler.step(val_loss)
    train_losses.append(train_loss)
    val_losses.append(val_loss)
 
    if epoch % 10 == 0:
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch}/{EPOCHS} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f} | LR: {lr:.6f}")
 
    #early stopping 
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'val_loss': val_loss}, "best_model.pt")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best val MSE: {best_val_loss:.6f})")
            break
 
#load the best model for evaluation
checkpoint = torch.load("best_model.pt")
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Best model loaded (Val MSE: {checkpoint['val_loss']:.6f})")
 
model.eval()
with torch.no_grad():
    val_pred_scaled = model(X_val_t.to(device)).cpu().numpy()
 
val_pred_orig = scaler.inverse_transform(val_pred_scaled)
y_val_orig    = scaler.inverse_transform(y_val.reshape(-1, 1))
 
mae  = np.mean(np.abs(val_pred_orig - y_val_orig)) #mean absolute error
mse  = np.mean((val_pred_orig - y_val_orig) ** 2) #mean squared error
rmse = np.sqrt(mse) #root mean squared error
mape = np.mean(np.abs((val_pred_orig - y_val_orig) / (y_val_orig))) * 100 #mean absolute percentage error 
print(f"MAE  : {mae:.4f}")
print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAPE : {mape:.2f}%")
 
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label="Train MSE")
ax1.plot(val_losses, label="Val MSE")
ax1.set_title("Loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("MSE Loss")
ax1.legend()

n = min(300, len(y_val_orig))
ax2.plot(y_val_orig[:n], label="Real")
ax2.plot(val_pred_orig[:n], label="Predicted", linestyle="--")
ax2.set_title(f"Prediction - MAE={mae:.4f} | MAPE={mape:.2f}%")
ax2.set_xlabel("Time step")
ax2.set_ylabel("Laser measurement")
ax2.legend()

plt.tight_layout()
plt.show()
