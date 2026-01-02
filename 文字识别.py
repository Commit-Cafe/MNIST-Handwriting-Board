import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw
import tkinter.ttk as ttk
import numpy as np
import os

# 定义改进的CNN模型
class DigitClassifier(nn.Module):
    def __init__(self):
        super(DigitClassifier, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# 训练模型
def train_model():
    transform = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)

    validation_dataset = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
    validation_loader = torch.utils.data.DataLoader(validation_dataset, batch_size=64, shuffle=False)

    model = DigitClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    for epoch in range(20):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        scheduler.step()
        val_accuracy = evaluate_model(model, validation_loader)
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}, Validation Accuracy: {val_accuracy:.2%}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(script_dir, "mnist_model.pth")
    torch.save(model.state_dict(), save_path)
    print(f"Model trained and saved to {save_path}")

# 验证模型
def evaluate_model(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

# 画板实现
class DrawingApp:
    def __init__(self, model_path):
        self.model = DigitClassifier()
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()

        self.root = tk.Tk()
        self.root.title("手写数字识别")
        self.root.configure(bg='#003153')  # Prussian Blue background
        
        # Main container
        main_frame = tk.Frame(self.root, bg='#003153')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left frame for drawing
        left_frame = tk.Frame(main_frame, bg='#003153')
        left_frame.pack(side=tk.LEFT, padx=10)

        self.canvas = tk.Canvas(left_frame, width=280, height=280, bg="white", highlightthickness=0)
        self.canvas.pack()
        
        btn_frame = tk.Frame(left_frame, bg='#003153')
        btn_frame.pack(fill=tk.X, pady=5)

        self.clear_button = tk.Button(btn_frame, text="清空", command=self.clear_canvas, bg='#E3C79F', fg='#003153', font=("Arial", 10, "bold"))
        self.clear_button.pack(side=tk.LEFT, expand=True, fill=tk.X)

        # Right frame for probabilities
        right_frame = tk.Frame(main_frame, bg='#003153')
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10)
        
        tk.Label(right_frame, text="实时识别概率", font=("Arial", 12, "bold"), bg='#003153', fg='#E3C79F').pack(pady=(0, 10))
        
        # Configure custom progressbar style
        style = ttk.Style()
        style.theme_use('clam') # Use 'clam' to support color customization
        style.configure("custom.Horizontal.TProgressbar", background='#E3C79F', troughcolor='#003153', bordercolor='#003153', lightcolor='#E3C79F', darkcolor='#E3C79F')
        
        self.prob_bars = []
        self.prob_labels = []
        
        for i in range(10):
            frame = tk.Frame(right_frame, bg='#003153')
            frame.pack(fill=tk.X, pady=5)
            
            lbl = tk.Label(frame, text=f"{i}: ", width=3, bg='#003153', fg='#E3C79F', font=("Arial", 10, "bold"))
            lbl.pack(side=tk.LEFT)
            
            # Progress bar with custom style
            bar = ttk.Progressbar(frame, orient=tk.HORIZONTAL, length=150, mode='determinate', maximum=100, style="custom.Horizontal.TProgressbar")
            bar.pack(side=tk.LEFT, padx=5)
            self.prob_bars.append(bar)
            
            # Percentage label
            pct_lbl = tk.Label(frame, text="0.0%", width=6, bg='#003153', fg='#E3C79F', font=("Arial", 10))
            pct_lbl.pack(side=tk.LEFT)
            self.prob_labels.append(pct_lbl)

        self.canvas.bind("<B1-Motion>", self.draw_and_predict)
        self.image = Image.new("L", (280, 280), color=0)
        self.draw_instance = ImageDraw.Draw(self.image)

    def draw_and_predict(self, event):
        self.draw(event)
        self.update_probs()

    def draw(self, event):
        x, y = event.x, event.y
        r = 8
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="black")
        self.draw_instance.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), color=0)
        self.draw_instance = ImageDraw.Draw(self.image)
        # Reset bars
        for i in range(10):
            self.prob_bars[i]['value'] = 0
            self.prob_labels[i].config(text="0.0%")

    def _get_prediction(self):
        # Preprocessing: crop the digit and resize it to 20x20, then pad to 28x28
        img_array = np.array(self.image)
        coords = np.argwhere(img_array > 0)
        
        if coords.size == 0:
            return None, None

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        
        # Crop the digit
        cropped = self.image.crop((x_min, y_min, x_max + 1, y_max + 1))
        
        # Resize maintaining aspect ratio to fit in 20x20 box
        w, h = cropped.size
        ratio = min(20 / w, 20 / h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Create a new 28x28 black image and paste the resized digit in the center
        final_img = Image.new("L", (28, 28), color=0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        final_img.paste(resized, (paste_x, paste_y))
        
        # Normalize
        img_array = np.array(final_img, dtype=np.float32) / 255.0
        img_array = (img_array - 0.5) / 0.5 # Normalize to match training mean/std roughly
        
        img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            output = self.model(img_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)[0]
            predicted_digit = torch.argmax(output, dim=1).item()
            
        return predicted_digit, probs

    def update_probs(self):
        predicted_digit, probs = self._get_prediction()
        if probs is not None:
            for i in range(10):
                prob_val = probs[i].item() * 100
                self.prob_bars[i]['value'] = prob_val
                self.prob_labels[i].config(text=f"{prob_val:.1f}%")
                
                # Highlight the top prediction
                if i == predicted_digit:
                    self.prob_labels[i].config(fg="#E3C79F", font=("Arial", 11, "bold"))
                else:
                    self.prob_labels[i].config(fg="#E3C79F", font=("Arial", 10))

    def run(self):
        print("画板应用启动...")
        self.root.mainloop()

if __name__ == "__main__":
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "mnist_model.pth")

    # 1. 训练模型（如果已经训练过，可以注释掉这一部分）
    #train_model()

    # 2. 运行画板应用
    print("识别存在误差，请仔细甄别")
    if os.path.exists(model_path):
        app = DrawingApp(model_path)
        app.run()
    else:
        print(f"Model file not found at {model_path}, starting training...")
        train_model()
        app = DrawingApp(model_path)
        app.run()
