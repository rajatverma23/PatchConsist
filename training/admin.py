from django.contrib import admin
from .models import TrainingDataset, TrainingRun

@admin.register(TrainingDataset)
class TrainingDatasetAdmin(admin.ModelAdmin):
    list_display = ('name', 'project', 'created_at')
    list_filter = ('project',)
    search_fields = ('name', 'description')

@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = ('id', 'dataset', 'spear_approach', 'status', 'created_at', 'updated_at')
    list_filter = ('status', 'spear_approach')
    search_fields = ('dataset__name',)
