from django.db import models
from django.contrib.auth.models import User
from django.db import transaction
from manuscripts.models import ManuscriptImage
from projects.models import ProjectLabel

class Annotation(models.Model):
    image = models.ForeignKey(ManuscriptImage, on_delete=models.CASCADE, related_name='annotations')
    label = models.ForeignKey(ProjectLabel, on_delete=models.SET_NULL, null=True, blank=True, related_name='annotations')
    field_values = models.JSONField(default=dict, blank=True)
    confidence = models.FloatField(default=1.0)
    notes = models.TextField(blank=True)
    annotator = models.ForeignKey(User, on_delete=models.CASCADE, related_name='annotations')
    timestamp = models.DateTimeField(auto_now_add=True)
    is_gold = models.BooleanField(default=False)

    class Meta:
        ordering = ['-timestamp']

    def save(self, *args, **kwargs):
        if self.is_gold:
            with transaction.atomic():
                # Set all other annotations for this image to is_gold=False
                Annotation.objects.filter(image=self.image).exclude(pk=self.pk).update(is_gold=False)
                super().save(*args, **kwargs)
        else:
            super().save(*args, **kwargs)

    def __str__(self):
        label_name = self.label.name if self.label else "No Label"
        return f"{self.image} - {label_name} ({self.annotator.username}) {'[GOLD]' if self.is_gold else ''}"
