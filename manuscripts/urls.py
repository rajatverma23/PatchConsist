from django.urls import path
from . import views

urlpatterns = [
    path('', views.manuscript_workspace, name='manuscript_workspace'),
    path('upload/<int:project_id>/', views.manuscript_upload, name='manuscript_upload'),
    path('images/<int:image_id>/', views.image_detail, name='image_detail'),
    path('images/<int:image_id>/metadata/save/', views.save_image_metadata, name='save_image_metadata'),
]
