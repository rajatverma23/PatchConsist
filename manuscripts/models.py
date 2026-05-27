from django.db import models
from projects.models import Project

def get_manuscript_file_path(instance, filename):
    # Store manuscript files inside media/manuscripts/project_<id>/<filename>
    return f"manuscripts/project_{instance.project.id}/{filename}"

def get_manuscript_page_path(instance, filename):
    # Store manuscript pages inside media/manuscripts/manuscript_<id>/pages/<filename>
    return f"manuscripts/manuscript_{instance.manuscript.id}/pages/{filename}"

class Manuscript(models.Model):
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='manuscripts')
    title = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    file = models.FileField(upload_to=get_manuscript_file_path)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.project.name} - {self.title}"

class ManuscriptImage(models.Model):
    manuscript = models.ForeignKey(Manuscript, on_delete=models.CASCADE, related_name='images')
    page_number = models.IntegerField(default=1)
    image = models.ImageField(upload_to=get_manuscript_page_path)
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['page_number', 'id']
        unique_together = ('manuscript', 'page_number')

    def __str__(self):
        return f"{self.manuscript.title} - Page {self.page_number}"

