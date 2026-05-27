from django.contrib import admin
from .models import LabelingFunction, LFExecutionResult

@admin.register(LabelingFunction)
class LabelingFunctionAdmin(admin.ModelAdmin):
    list_display = ('name', 'project', 'target_label', 'mode', 'active', 'version', 'created_by')
    list_filter = ('project', 'mode', 'active')
    search_fields = ('name', 'description')

@admin.register(LFExecutionResult)
class LFExecutionResultAdmin(admin.ModelAdmin):
    list_display = ('id', 'lf', 'image', 'predicted_label', 'confidence', 'abstain')
    list_filter = ('lf__project', 'abstain')
    search_fields = ('lf__name',)
