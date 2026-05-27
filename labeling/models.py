from django.db import models
from django.contrib.auth.models import User
from projects.models import Project, ProjectLabel
from manuscripts.models import ManuscriptImage

class LabelingFunction(models.Model):
    MODE_CHOICES = [
        ('rule', 'Rule Builder'),
        ('python', 'Python Code'),
    ]

    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='labeling_functions')
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    target_label = models.ForeignKey(ProjectLabel, on_delete=models.CASCADE, related_name='labeling_functions')
    mode = models.CharField(max_length=10, choices=MODE_CHOICES, default='rule')
    
    # Rules list: [{"field": "field_name", "operator": "equals|contains|in_range", "value": "check_value"}, ...]
    rules = models.JSONField(default=list, blank=True)
    
    # Python code: standard function text body
    code = models.TextField(blank=True)
    
    active = models.BooleanField(default=True)
    version = models.IntegerField(default=1)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name='labeling_functions')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        unique_together = ('project', 'name')

    def __str__(self):
        return f"{self.project.name} - {self.name} (v{self.version})"

class LFExecutionResult(models.Model):
    image = models.ForeignKey(ManuscriptImage, on_delete=models.CASCADE, related_name='lf_results')
    lf = models.ForeignKey(LabelingFunction, on_delete=models.CASCADE, related_name='execution_results')
    predicted_label = models.ForeignKey(ProjectLabel, on_delete=models.SET_NULL, null=True, blank=True)
    confidence = models.FloatField(default=1.0)
    abstain = models.BooleanField(default=True)
    execution_time = models.FloatField(default=0.0)  # in seconds
    error_message = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('image', 'lf')

    def __str__(self):
        outcome = "abstain" if self.abstain else (self.predicted_label.name if self.predicted_label else "error")
        return f"LF: {self.lf.name} on Image: {self.image.page_number} -> {outcome}"
