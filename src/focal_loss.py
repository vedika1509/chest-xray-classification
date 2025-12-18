"""
Focal Loss implementation for handling class imbalance.
Reference: "Focal Loss for Dense Object Detection" by Lin et al.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    
    where p_t is the predicted probability for the true class.
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weighting factor for rare class (default: 0.25)
            gamma: Focusing parameter (default: 2.0)
                - gamma=0: equivalent to cross-entropy
                - gamma>0: reduces loss for well-classified examples
            reduction: 'mean', 'sum', or 'none'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits tensor of shape (N, C) where C is number of classes
            targets: Ground truth labels of shape (N,)
        
        Returns:
            Focal loss value
        """
        # Compute cross-entropy loss
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # Compute probabilities
        p = F.softmax(inputs, dim=1)
        
        # Get probability of true class
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply alpha weighting
        # For binary classification, alpha applies to positive class
        alpha_t = torch.where(targets == 1, 
                             torch.tensor(self.alpha, device=targets.device),
                             torch.tensor(1.0 - self.alpha, device=targets.device))
        
        # Compute focal loss
        focal_loss = alpha_t * focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.
    Helps prevent overfitting by softening hard labels.
    """
    
    def __init__(self, smoothing=0.1, reduction='mean'):
        """
        Args:
            smoothing: Label smoothing factor (default: 0.1)
            reduction: 'mean', 'sum', or 'none'
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Logits tensor of shape (N, C)
            targets: Ground truth labels of shape (N,)
        
        Returns:
            Label-smoothed cross-entropy loss
        """
        log_probs = F.log_softmax(inputs, dim=1)
        num_classes = inputs.size(1)
        
        # Create smoothed labels
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        # Compute loss
        loss = torch.sum(-true_dist * log_probs, dim=1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

