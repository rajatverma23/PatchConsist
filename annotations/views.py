from django.shortcuts import redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.db import transaction

from manuscripts.models import ManuscriptImage
from projects.models import ProjectLabel
from .models import Annotation

@login_required
def add_annotation(request, image_id):
    image = get_object_or_404(ManuscriptImage, id=image_id, manuscript__project__owner=request.user)
    
    if request.method == 'POST':
        label_id = request.POST.get('label')
        confidence = request.POST.get('confidence', 1.0)
        notes = request.POST.get('notes', '')
        is_gold = request.POST.get('is_gold') == 'on'
        
        if not label_id:
            messages.error(request, "Label class is required.")
            return redirect('image_detail', image_id=image.id)
            
        label = get_object_or_404(ProjectLabel, id=label_id, project=image.manuscript.project)
        
        try:
            with transaction.atomic():
                Annotation.objects.create(
                    image=image,
                    label=label,
                    confidence=float(confidence),
                    notes=notes,
                    annotator=request.user,
                    is_gold=is_gold
                )
                messages.success(request, "Annotation added successfully.")
        except Exception as e:
            messages.error(request, f"Error saving annotation: {str(e)}")
            
    return redirect('image_detail', image_id=image.id)

@login_required
def mark_gold(request, image_id, annotation_id):
    image = get_object_or_404(ManuscriptImage, id=image_id, manuscript__project__owner=request.user)
    annotation = get_object_or_404(Annotation, id=annotation_id, image=image)
    
    try:
        annotation.is_gold = True
        annotation.save()
        messages.success(request, f"Annotation with label '{annotation.label.name}' set as Gold Standard.")
    except Exception as e:
        messages.error(request, f"Error updating gold status: {str(e)}")
        
    return redirect('image_detail', image_id=image.id)

@login_required
def delete_annotation(request, image_id, annotation_id):
    image = get_object_or_404(ManuscriptImage, id=image_id, manuscript__project__owner=request.user)
    annotation = get_object_or_404(Annotation, id=annotation_id, image=image)
    
    name = annotation.label.name if annotation.label else "unlabeled"
    annotation.delete()
    messages.success(request, f"Annotation '{name}' deleted.")
    
    return redirect('image_detail', image_id=image.id)
