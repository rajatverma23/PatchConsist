from django.db import models
from django.contrib.auth.models import User

class Project(models.Model):
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True)
    owner = models.ForeignKey(User, on_delete=models.CASCADE, related_name='projects')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return self.name

class ProjectLabel(models.Model):
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='labels')
    name = models.CharField(max_length=100)
    description = models.TextField(blank=True)
    color = models.CharField(max_length=7, default='#3b82f6')  # e.g., #3b82f6 (tailwindcss blue-500)

    class Meta:
        unique_together = ('project', 'name')

    def __str__(self):
        return f"{self.project.name} - {self.name}"

class FieldDefinition(models.Model):
    FIELD_TYPE_CHOICES = [
        ('text', 'Text'),
        ('number', 'Number'),
        ('dropdown', 'Dropdown'),
        ('multi-select', 'Multi-select'),
        ('boolean', 'Boolean'),
        ('date', 'Date'),
        ('long text', 'Long Text'),
    ]

    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name='fields')
    name = models.CharField(max_length=100)
    field_type = models.CharField(max_length=20, choices=FIELD_TYPE_CHOICES)
    allowed_options = models.TextField(blank=True, help_text="For Dropdown or Multi-select, enter options separated by commas.")
    required = models.BooleanField(default=False)
    display_order = models.IntegerField(default=0)

    class Meta:
        ordering = ['display_order', 'id']
        unique_together = ('project', 'name')

    def __str__(self):
        return f"{self.project.name} - {self.name} ({self.get_field_type_display()})"
