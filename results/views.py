from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.db import transaction
from django.urls import reverse

from projects.models import Project, ProjectLabel
from training.models import TrainingRun
from annotations.models import Annotation
from .models import Prediction

@login_required
def predictions_explorer(request):
    project_id = request.GET.get('project')
    run_id = request.GET.get('run')
    
    run = None
    if run_id:
        run = get_object_or_404(TrainingRun, id=run_id, dataset__project__owner=request.user)
        project = run.dataset.project
    elif project_id:
        project = get_object_or_404(Project, id=project_id, owner=request.user)
        # Find latest completed run for this project
        run = TrainingRun.objects.filter(dataset__project=project, status='completed').order_by('-created_at').first()
    else:
        # Get user's first project
        first_project = Project.objects.filter(owner=request.user).first()
        if not first_project:
            messages.info(request, "Please create a project first.")
            return redirect('dashboard')
        return redirect(f"{reverse('predictions_explorer')}?project={first_project.id}")
        
    runs = TrainingRun.objects.filter(dataset__project=project, status='completed').order_by('-created_at')
    
    predictions = []
    labels = project.labels.all()
    
    filter_class = request.GET.get('class_label')
    filter_conflict = request.GET.get('conflict') == 'true'
    filter_human = request.GET.get('human') == 'true'
    
    total_predictions_count = 0
    if run:
        predictions_queryset = Prediction.objects.filter(run=run)
        
        if filter_class:
            predictions_queryset = predictions_queryset.filter(predicted_label_id=filter_class)
        if filter_conflict:
            predictions_queryset = predictions_queryset.filter(conflicts=True)
        if filter_human:
            # Images that have a gold standard annotation
            predictions_queryset = predictions_queryset.filter(image__annotations__is_gold=True).distinct()
            
        predictions_queryset = predictions_queryset.order_by('image__manuscript__title', 'image__page_number')
        total_predictions_count = predictions_queryset.count()
        
        from django.core.paginator import Paginator
        paginator = Paginator(predictions_queryset, 10)
        page_number = request.GET.get('page')
        page_obj = paginator.get_page(page_number)
        predictions = page_obj
        
    context = {
        'project': project,
        'active_project': project,
        'run': run,
        'runs': runs,
        'predictions': predictions,
        'total_predictions_count': total_predictions_count,
        'labels': labels,
        'filter_class': filter_class,
        'filter_conflict': filter_conflict,
        'filter_human': filter_human,
        'projects': Project.objects.filter(owner=request.user)
    }
    return render(request, 'results/predictions.html', context)

@login_required
def accept_prediction(request, prediction_id):
    prediction = get_object_or_404(Prediction, id=prediction_id, run__dataset__project__owner=request.user)
    
    if not prediction.predicted_label:
        messages.error(request, "Cannot accept an abstained prediction.")
        return redirect(f"{reverse('predictions_explorer')}?run={prediction.run.id}")
        
    try:
        with transaction.atomic():
            # Create verified Gold Annotation
            Annotation.objects.create(
                image=prediction.image,
                label=prediction.predicted_label,
                confidence=prediction.probability,
                notes=f"Accepted and verified from SPEAR execution Run #{prediction.run.id}",
                annotator=request.user,
                is_gold=True
            )
            messages.success(request, f"Prediction '{prediction.predicted_label.name}' accepted as verified Gold Standard for page {prediction.image.page_number}!")
    except Exception as e:
        messages.error(request, f"Error accepting prediction: {str(e)}")
        
    return redirect(f"{reverse('predictions_explorer')}?run={prediction.run.id}")

@login_required
def correct_prediction(request, prediction_id):
    prediction = get_object_or_404(Prediction, id=prediction_id, run__dataset__project__owner=request.user)
    
    if request.method == 'POST':
        label_id = request.POST.get('label')
        if not label_id:
            messages.error(request, "Please select a label to correct the prediction.")
            return redirect(f"{reverse('predictions_explorer')}?run={prediction.run.id}")
            
        label = get_object_or_404(ProjectLabel, id=label_id, project=prediction.run.dataset.project)
        
        try:
            with transaction.atomic():
                # Create corrected Gold Annotation
                Annotation.objects.create(
                    image=prediction.image,
                    label=label,
                    confidence=1.0,
                    notes=f"Corrected manually from SPEAR execution Run #{prediction.run.id}",
                    annotator=request.user,
                    is_gold=True
                )
                messages.success(request, f"Prediction corrected manually to '{label.name}' for page {prediction.image.page_number}!")
        except Exception as e:
            messages.error(request, f"Error correcting prediction: {str(e)}")
            
    return redirect(f"{reverse('predictions_explorer')}?run={prediction.run.id}")
