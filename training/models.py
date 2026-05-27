from django.db import models
from projects.models import Project, ProjectLabel
from labeling.models import LabelingFunction
from manuscripts.models import ManuscriptImage

class TrainingDataset(models.Model):
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='training_datasets')
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    
    # We restrict dataset to specific labels and LFs
    labeling_functions = models.ManyToManyField(LabelingFunction, related_name='datasets')
    
    # Selected images for the dataset
    labelled_images = models.ManyToManyField(ManuscriptImage, related_name='datasets_labelled', blank=True)
    unlabelled_images = models.ManyToManyField(ManuscriptImage, related_name='datasets_unlabelled', blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.project.name} - {self.name}"

class TrainingRun(models.Model):
    STATUS_CHOICES = [
        ('queued', 'Queued'),
        ('running', 'Running'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]

    dataset = models.ForeignKey(TrainingDataset, on_delete=models.CASCADE, related_name='runs')
    spear_approach = models.CharField(max_length=50, default='majority_vote')  # cage, majority_vote, etc.
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='queued')
    
    logs = models.TextField(blank=True)
    parameters = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    
    model_artifact = models.CharField(max_length=255, blank=True)
    error_message = models.TextField(blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"Run {self.id} ({self.spear_approach}) - {self.status}"
