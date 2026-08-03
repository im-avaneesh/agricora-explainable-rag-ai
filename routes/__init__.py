from routes.home import home_bp
from routes.diagnose import diagnose_bp
from routes.dashboard import dashboard_bp
from routes.history import history_bp

def register_routes(app):
    app.register_blueprint(home_bp)
    app.register_blueprint(diagnose_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(history_bp)
