from flask import Flask
from config import Config
from routes import register_routes
from services.database_service import init_db

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Initialize directories
    config_class.init_app(app)

    # Initialize Database
    init_db(app)

    # Register blueprints (routes)
    register_routes(app)

    # Register error handlers
    from flask import render_template
    
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template('404.html'), 404
        
    @app.errorhandler(500)
    def internal_server_error(e):
        return render_template('500.html'), 500

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', debug=True, port=5001)
