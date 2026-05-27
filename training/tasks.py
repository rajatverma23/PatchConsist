import traceback
from celery import shared_task
from django.db import transaction

from .models import TrainingRun
from results.models import Prediction
from services.spear_runner import run_majority_vote, run_cage_model

@shared_task
def run_training_model_task(run_id):
    """
    Celery task that executes Majority Vote or CAGE label aggregation asynchronously.
    """
    try:
        run = TrainingRun.objects.get(id=run_id)
    except TrainingRun.DoesNotExist:
        return f"Run {run_id} does not exist."
        
    # Update run status to running
    run.status = 'running'
    run.logs = "Initialised training execution...\n"
    run.save()
    
    try:
        dataset = run.dataset
        project = dataset.project
        
        # Gather all active labeling functions in dataset
        lfs = list(dataset.labeling_functions.filter(active=True))
        if not lfs:
            raise ValueError("No active labeling functions selected in the dataset.")
            
        # Combine images
        labelled_imgs = list(dataset.labelled_images.all())
        unlabelled_imgs = list(dataset.unlabelled_images.all())
        all_images = list(set(labelled_imgs + unlabelled_imgs))
        
        if not all_images:
            raise ValueError("No images selected in the dataset.")
            
        run.logs += f"Found {len(lfs)} active labeling functions.\n"
        run.logs += f"Processing {len(all_images)} manuscript folios ({len(labelled_imgs)} labelled, {len(unlabelled_imgs)} unlabelled).\n"
        run.save()
        
        # Execute aggregation approach
        approach = run.spear_approach.lower()
        predictions_data = []
        
        if approach == 'majority_vote':
            run.logs += "Running Majority Vote aggregator...\n"
            run.save()
            predictions_data = run_majority_vote(project, all_images, lfs)
        elif approach == 'cage':
            run.logs += "Running SPEAR CAGE graphical model (epochs=100)...\n"
            run.save()
            predictions_data = run_cage_model(project, all_images, lfs, n_epochs=100, lr=0.01)
        else:
            raise ValueError(f"Unknown spear approach: {run.spear_approach}")
            
        # Save predictions in a transaction
        with transaction.atomic():
            # Clear old predictions
            Prediction.objects.filter(run=run).delete()
            
            # Save predictions
            for p in predictions_data:
                Prediction.objects.create(
                    run=run,
                    image=p['image'],
                    predicted_label=p['predicted_label'],
                    probability=p['probability'],
                    top_k=p['top_k'],
                    lf_votes=p['lf_votes'],
                    conflicts=p['conflicts']
                )
                
        # Calculate metrics
        total = len(predictions_data)
        covered = sum(1 for p in predictions_data if p['predicted_label'] is not None)
        conflicted = sum(1 for p in predictions_data if p['conflicts'])
        
        # Evaluate accuracy against gold labels if present
        gold_total = 0
        gold_correct = 0
        
        for p in predictions_data:
            gold_anno = p['image'].annotations.filter(is_gold=True).first()
            if gold_anno and gold_anno.label:
                gold_total += 1
                if p['predicted_label'] == gold_anno.label:
                    gold_correct += 1
                    
        coverage_rate = (covered / total) if total > 0 else 0.0
        conflict_rate = (conflicted / total) if total > 0 else 0.0
        accuracy = (gold_correct / gold_total) if gold_total > 0 else None
        
        metrics = {
            'total_instances': total,
            'coverage_rate': float(coverage_rate),
            'conflict_rate': float(conflict_rate),
            'gold_instances': gold_total,
            'accuracy': float(accuracy) if accuracy is not None else None
        }
        
        run.metrics = metrics
        run.status = 'completed'
        run.logs += f"Execution finished successfully.\nCoverage: {coverage_rate*100:.1f}%\nConflicts: {conflict_rate*100:.1f}%\n"
        if accuracy is not None:
            run.logs += f"Empirical Accuracy: {accuracy*100:.1f}%\n"
        run.save()
        
    except Exception as e:
        err_msg = traceback.format_exc()
        run.status = 'failed'
        run.error_message = str(e)
        run.logs += f"\nRuntime error during execution:\n{err_msg}\n"
        run.save()
