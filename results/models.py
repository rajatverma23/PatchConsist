from django.db import models
from training.models import TrainingRun
from manuscripts.models import ManuscriptImage
from projects.models import ProjectLabel

class Prediction(models.Model):
    run = models.ForeignKey(TrainingRun, on_delete=models.CASCADE, related_name='predictions')
    image = models.ForeignKey(ManuscriptImage, on_delete=models.CASCADE, related_name='predictions')
    predicted_label = models.ForeignKey(ProjectLabel, on_delete=models.SET_NULL, null=True, blank=True)
    probability = models.FloatField(default=0.0)
    
    # Store list of top-k label predictions: [{"label_id": 1, "label_name": "Grantha", "probability": 0.85}, ...]
    top_k = models.JSONField(default=list, blank=True)
    
    # Store labeling function votes: {"lf_id": {"name": "LF1", "vote_label_id": 2, "vote_label_name": "Nandinagari"}}
    lf_votes = models.JSONField(default=dict, blank=True)
    
    conflicts = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('run', 'image')

    def __str__(self):
        lbl = self.predicted_label.name if self.predicted_label else "Abstain"
        return f"Prediction for Image {self.image.id} in Run {self.run.id} -> {lbl} (p={self.probability:.2f})"
