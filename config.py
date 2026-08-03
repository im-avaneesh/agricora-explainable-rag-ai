import os

class Config:
    # Basic Flask configuration
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'super-secret-dev-key'
    
    # Path configuration
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'train')
    
    # Model configuration
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'trained_model.keras')
    CLASS_INDICES_PATH = os.path.join(MODEL_DIR, 'class_indices.json')
    
    # Upload and static file configuration
    STATIC_FOLDER = os.path.join(BASE_DIR, 'static')
    UPLOAD_FOLDER = os.path.join(STATIC_FOLDER, 'uploads')
    HEATMAP_FOLDER = os.path.join(STATIC_FOLDER, 'heatmaps')
    REPORTS_FOLDER = os.path.join(BASE_DIR, 'reports')
    
    # File rules
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
    
    # Database
    DATABASE_PATH = os.path.join(BASE_DIR, 'database', 'predictions.db')

    @staticmethod
    def init_app(app):
        # Create directories if they do not exist
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.HEATMAP_FOLDER, exist_ok=True)
        os.makedirs(Config.REPORTS_FOLDER, exist_ok=True)
        os.makedirs(os.path.join(Config.BASE_DIR, 'database'), exist_ok=True)
