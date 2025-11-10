from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('property-predict/', views.property_predict, name='property_predict'),
    path('predict/', views.predict_price, name='predict_price'),
    path('predict-property/', views.predict_property_price, name='predict_property_price'),
    path('evaluate/', views.evaluate_models, name='evaluate_models'),
    path('analytics/', views.analytics_data, name='analytics_data'),
    path('property-analytics/', views.property_analytics_data, name='property_analytics_data'),
]