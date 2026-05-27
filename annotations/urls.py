from django.urls import path
from . import views

urlpatterns = [
    path('images/<int:image_id>/add/', views.add_annotation, name='add_annotation'),
    path('images/<int:image_id>/<int:annotation_id>/gold/', views.mark_gold, name='mark_gold'),
    path('images/<int:image_id>/<int:annotation_id>/delete/', views.delete_annotation, name='delete_annotation'),
]
