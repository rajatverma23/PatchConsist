from django.urls import path
from . import views

urlpatterns = [
    path('', views.predictions_explorer, name='predictions_explorer'),
    path('predictions/', views.predictions_explorer, name='predictions_explorer_alias'),  # alias path
    path('accept/<int:prediction_id>/', views.accept_prediction, name='accept_prediction'),
    path('correct/<int:prediction_id>/', views.correct_prediction, name='correct_prediction'),
]
