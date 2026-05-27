from django.contrib import admin
from .models import Prediction

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('id', 'run', 'image', 'predicted_label', 'probability', 'conflicts')
    list_filter = ('run', 'conflicts', 'predicted_label__project')
    search_fields = ('predicted_label__name',)
