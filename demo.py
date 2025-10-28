"""
Demo script for Bio-Inspired Agentic CNN
Demonstrates the architecture on CIFAR-10 dataset
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from orchestrator import AgenticCNN


def visualize_attention_maps(model, image, label, class_names):
    """
    Visualize attention maps from different agents.
    """
    model.eval()
    with torch.no_grad():
        # Add batch dimension
        image_batch = image.unsqueeze(0)
        
        # Get predictions and attention maps
        output = model(image_batch, return_attention=True)
        attention_maps = output['attention_maps']
        prediction = output['predictions'][0].item()
        confidences = output['confidences'][0]
        agent_weights = output['agent_weights'][0]
        
        # Create visualization
        num_agents = len(attention_maps)
        fig, axes = plt.subplots(2, num_agents + 1, figsize=(20, 8))
        
        # Original image
        img_display = image.permute(1, 2, 0).cpu().numpy()
        img_display = (img_display - img_display.min()) / (img_display.max() - img_display.min())
        
        axes[0, 0].imshow(img_display)
        axes[0, 0].set_title(f'Original\nTrue: {class_names[label]}\nPred: {class_names[prediction]}')
        axes[0, 0].axis('off')
        
        axes[1, 0].axis('off')
        
        # Attention maps for each agent
        for idx, (agent_id, attention) in enumerate(attention_maps.items(), 1):
            attention_np = attention[0, 0].cpu().numpy()
            
            # Show attention map
            axes[0, idx].imshow(attention_np, cmap='hot')
            axes[0, idx].set_title(f'{agent_id}\nWeight: {agent_weights[idx-1]:.3f}')
            axes[0, idx].axis('off')
            
            # Show attended image
            attended_img = img_display * attention_np[:, :, np.newaxis]
            axes[1, idx].imshow(attended_img)
            axes[1, idx].set_title(f'Attended View\nConf: {confidences[idx-1]:.3f}')
            axes[1, idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('attention_visualization.png', dpi=150, bbox_inches='tight')
        print("Attention visualization saved to 'attention_visualization.png'")
        plt.close()


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs['logits'], targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        predictions = outputs['predictions']
        total += targets.size(0)
        correct += predictions.eq(targets).sum().item()
        
        if batch_idx % 100 == 99:
            print(f'  Batch [{batch_idx+1}] Loss: {running_loss/100:.3f} | Acc: {100.*correct/total:.2f}%')
            running_loss = 0.0
    
    return 100. * correct / total


def test(model, test_loader, device):
    """Test the model"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            predictions = outputs['predictions']
            total += targets.size(0)
            correct += predictions.eq(targets).sum().item()
    
    accuracy = 100. * correct / total
    return accuracy


def analyze_agent_contributions(model, test_loader, device, num_samples=100):
    """
    Analyze which agents contribute most to predictions.
    """
    model.eval()
    agent_contributions = {}
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            if batch_idx >= num_samples // test_loader.batch_size:
                break
                
            inputs = inputs.to(device)
            contributions = model.get_agent_contributions(inputs)
            
            for agent_id, score in contributions.items():
                if agent_id not in agent_contributions:
                    agent_contributions[agent_id] = []
                agent_contributions[agent_id].append(score)
    
    # Average contributions
    avg_contributions = {k: np.mean(v) for k, v in agent_contributions.items()}
    
    print("\n" + "="*60)
    print("AGENT CONTRIBUTION ANALYSIS")
    print("="*60)
    for agent_id, score in sorted(avg_contributions.items(), key=lambda x: x[1], reverse=True):
        print(f"{agent_id:25s}: {score:.4f} ({score*100:.2f}%)")
    print("="*60 + "\n")
    
    return avg_contributions


def main():
    print("="*60)
    print("BIO-INSPIRED AGENTIC CNN DEMO")
    print("="*60)
    print("\nThis architecture mimics the human eye's photoreceptor system:")
    print("  - Rod-like agents: Edge and motion detection")
    print("  - Cone-like agents: Color-specific processing (R, G, B)")
    print("  - Fovea-like agents: High-resolution detail extraction")
    print("  - Peripheral agents: Global context understanding")
    print("="*60 + "\n")
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Hyperparameters
    num_epochs = 5
    batch_size = 128
    learning_rate = 0.001
    
    # Data preparation
    print("Loading CIFAR-10 dataset...")
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}\n")
    
    # Initialize model
    print("Initializing Agentic CNN with 6 specialized agents...")
    model = AgenticCNN(num_classes=10, input_channels=3).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training loop
    print("Starting training...\n")
    best_acc = 0.0
    
    for epoch in range(num_epochs):
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_acc = test(model, test_loader, device)
        scheduler.step()
        
        print(f"  Train Accuracy: {train_acc:.2f}%")
        print(f"  Test Accuracy: {test_acc:.2f}%")
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'best_agentic_cnn.pth')
            print(f"  ✓ New best model saved!")
        print()
    
    print(f"Training completed! Best test accuracy: {best_acc:.2f}%\n")
    
    # Analyze agent contributions
    print("Analyzing agent contributions...")
    analyze_agent_contributions(model, test_loader, device)
    
    # Visualize attention maps
    print("Generating attention map visualization...")
    model.eval()
    test_image, test_label = test_dataset[0]
    visualize_attention_maps(model, test_image, test_label, class_names)
    
    print("\n" + "="*60)
    print("DEMO COMPLETED!")
    print("="*60)
    print("\nKey Features Demonstrated:")
    print("  ✓ Multiple specialized agents (like photoreceptors)")
    print("  ✓ Agentic attention mechanisms")
    print("  ✓ Inter-agent communication")
    print("  ✓ Adaptive agent weighting")
    print("  ✓ Feature fusion from diverse perspectives")
    print("\nFiles generated:")
    print("  - best_agentic_cnn.pth (trained model)")
    print("  - attention_visualization.png (agent attention maps)")
    print("="*60)


if __name__ == '__main__':
    main()
