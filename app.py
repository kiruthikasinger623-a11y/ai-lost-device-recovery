from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    redirect,
    url_for,
    session
)

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import or_

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from werkzeug.security import generate_password_hash, check_password_hash

from functools import wraps

import cv2
import numpy as np
import os
import secrets


# ==========================================
# APP CONFIGURATION
# ==========================================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///devices.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

app.config["SECRET_KEY"] = "change-this-secret-key"

db = SQLAlchemy(app)

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


# ==========================================
# ADMIN LOGIN
# ==========================================

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"


# ==========================================
# USER MODEL
# ==========================================

class User(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(150),
        nullable=False
    )

    email = db.Column(
        db.String(150),
        unique=True,
        nullable=False
    )

    phone = db.Column(
        db.String(30),
        nullable=False
    )

    password_hash = db.Column(
        db.String(300),
        nullable=False
    )


# ==========================================
# DEVICE MODEL
# ==========================================

class Device(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    status = db.Column(
        db.String(20),
        nullable=False
    )

    device_type = db.Column(
        db.String(100),
        nullable=False
    )

    brand = db.Column(
        db.String(100),
        nullable=False
    )

    model = db.Column(
        db.String(100),
        nullable=False
    )

    color = db.Column(
        db.String(100),
        nullable=False
    )

    image_filename = db.Column(
        db.String(300),
        nullable=False
    )


# ==========================================
# DEVICE CONTACT MODEL
# ==========================================

class DeviceContact(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    device_id = db.Column(
        db.Integer,
        nullable=False,
        unique=True
    )

    name = db.Column(
        db.String(150),
        nullable=False
    )

    email = db.Column(
        db.String(150),
        nullable=False
    )

    phone = db.Column(
        db.String(30),
        nullable=False
    )


# ==========================================
# RECOVERY CASE MODEL
# ==========================================

class RecoveryCase(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    case_code = db.Column(
        db.String(30),
        unique=True,
        nullable=False
    )

    lost_device_id = db.Column(
        db.Integer,
        nullable=False
    )

    found_device_id = db.Column(
        db.Integer,
        nullable=False
    )

    requester_name = db.Column(
        db.String(150),
        nullable=False
    )

    requester_email = db.Column(
        db.String(150),
        nullable=False
    )

    requester_phone = db.Column(
        db.String(30),
        nullable=False
    )

    reason = db.Column(
        db.Text,
        nullable=False
    )

    status = db.Column(
        db.String(30),
        nullable=False,
        default="PENDING"
    )


# ==========================================
# OLD RECOVERY REQUEST MODEL
# ==========================================

class RecoveryRequest(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    device_id = db.Column(
        db.Integer,
        nullable=False
    )

    requester_name = db.Column(
        db.String(150),
        nullable=False
    )

    requester_email = db.Column(
        db.String(150),
        nullable=False
    )

    requester_phone = db.Column(
        db.String(30),
        nullable=False
    )

    reason = db.Column(
        db.Text,
        nullable=False
    )

    status = db.Column(
        db.String(30),
        nullable=False,
        default="PENDING"
    )


# ==========================================
# USER LOGIN REQUIRED
# ==========================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if not session.get("user_id"):

            return redirect(
                url_for("login")
            )

        return function(
            *args,
            **kwargs
        )

    return wrapper


# ==========================================
# ADMIN LOGIN REQUIRED
# ==========================================

def admin_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if not session.get(
            "admin_logged_in"
        ):

            return redirect(
                url_for("admin_login")
            )

        return function(
            *args,
            **kwargs
        )

    return wrapper


# ==========================================
# HOME
# ==========================================

@app.route("/")
def home():

    user = None

    if session.get("user_id"):

        user = User.query.get(
            session["user_id"]
        )

    return render_template(
        "index.html",
        user=user
    )


# ==========================================
# PWA SERVICE WORKER
# ==========================================

@app.route("/sw.js")
def service_worker():

    return send_from_directory(
        app.root_path,
        "sw.js",
        mimetype="application/javascript"
    )


# ==========================================
# USER REGISTER
# ==========================================

@app.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    if request.method == "POST":

        name = request.form.get(
            "name",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        phone = request.form.get(
            "phone",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        )


        if not name:

            return render_template(
                "register.html",
                error="Please enter your name."
            )


        if not email:

            return render_template(
                "register.html",
                error="Please enter your email."
            )


        if not phone:

            return render_template(
                "register.html",
                error="Please enter your phone number."
            )


        if len(password) < 6:

            return render_template(
                "register.html",
                error="Password must contain at least 6 characters."
            )


        existing_user = User.query.filter_by(
            email=email
        ).first()


        if existing_user:

            return render_template(
                "register.html",
                error="An account with this email already exists."
            )


        new_user = User(

            name=name,

            email=email,

            phone=phone,

            password_hash=
                generate_password_hash(
                    password
                )

        )


        db.session.add(
            new_user
        )

        db.session.commit()


        return redirect(
            url_for("login")
        )


    return render_template(
        "register.html"
    )


# ==========================================
# USER LOGIN
# ==========================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )


        user = User.query.filter_by(
            email=email
        ).first()


        if (
            user
            and
            check_password_hash(
                user.password_hash,
                password
            )
        ):

            session["user_id"] = user.id

            return redirect(
                url_for("home")
            )


        return render_template(
            "login.html",
            error="Invalid email or password."
        )


    return render_template(
        "login.html"
    )


# ==========================================
# USER LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.pop(
        "user_id",
        None
    )

    return redirect(
        url_for("home")
    )


# ==========================================
# SERVE UPLOADED IMAGES
# ==========================================

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ==========================================
# UPLOAD DEVICE
# ==========================================

@app.route(
    "/upload",
    methods=["POST"]
)
@login_required
def upload():

    user = User.query.get(
        session["user_id"]
    )


    status = request.form.get(
        "status",
        ""
    ).strip().upper()

    device_type = request.form.get(
        "device_type",
        ""
    ).strip().lower()

    brand = request.form.get(
        "brand",
        ""
    ).strip().lower()

    model = request.form.get(
        "model",
        ""
    ).strip().lower()

    color = request.form.get(
        "color",
        ""
    ).strip().lower()

    file = request.files.get(
        "device_image"
    )


    if not status:

        return "Please select Lost or Found."


    if not device_type:

        return "Please select a device type."


    if not brand:

        return "Please enter the brand."


    if not model:

        return "Please enter the model."


    if not color:

        return "Please enter the color."


    if not file or file.filename == "":

        return "Please select a device image."


    # ------------------------------------------
    # DUPLICATE CHECK
    # ------------------------------------------

    duplicate = Device.query.filter_by(

        status=status,

        device_type=device_type,

        brand=brand,

        model=model,

        color=color

    ).first()


    if duplicate:

        return render_template(
            "duplicate.html",
            device=duplicate
        )


    # ------------------------------------------
    # SAVE IMAGE
    # ------------------------------------------

    filename = file.filename

    file_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        filename
    )

    file.save(
        file_path
    )


    # ------------------------------------------
    # CREATE DEVICE
    # ------------------------------------------

    new_device = Device(

        status=status,

        device_type=device_type,

        brand=brand,

        model=model,

        color=color,

        image_filename=filename

    )


    db.session.add(
        new_device
    )

    db.session.commit()


    # ------------------------------------------
    # SAVE REPORTER CONTACT
    # ------------------------------------------

    existing_contact = DeviceContact.query.filter_by(
        device_id=new_device.id
    ).first()


    if not existing_contact:

        new_contact = DeviceContact(

            device_id=new_device.id,

            name=user.name,

            email=user.email,

            phone=user.phone

        )


        db.session.add(
            new_contact
        )

        db.session.commit()


    return render_template(
        "success.html",
        device=new_device
    )


# ==========================================
# DEVICES - SEARCH & FILTER
# ==========================================

@app.route("/devices")
def devices():

    search = request.args.get(
        "search",
        ""
    ).strip()

    status = request.args.get(
        "status",
        ""
    ).strip().upper()

    device_type = request.args.get(
        "device_type",
        ""
    ).strip().lower()


    query = Device.query


    if search:

        search_text = f"%{search}%"

        query = query.filter(

            or_(

                Device.brand.ilike(
                    search_text
                ),

                Device.model.ilike(
                    search_text
                ),

                Device.color.ilike(
                    search_text
                )

            )

        )


    if status:

        query = query.filter(
            Device.status == status
        )


    if device_type:

        query = query.filter(
            Device.device_type == device_type
        )


    all_devices = query.order_by(
        Device.id.desc()
    ).all()


    return render_template(

        "devices.html",

        devices=all_devices,

        search=search,

        status=status,

        device_type=device_type

    )


# ==========================================
# FIELD MATCH
# ==========================================

def calculate_field_match(
    value1,
    value2
):

    value1 = value1.strip().lower()

    value2 = value2.strip().lower()


    if value1 == value2:

        return 100.0


    if (
        value1 in value2
        or
        value2 in value1
    ):

        return 70.0


    return 0.0


# ==========================================
# TEXT SIMILARITY
# ==========================================

def calculate_text_similarity(
    device1,
    device2
):

    text1 = (

        f"{device1.device_type} "

        f"{device1.brand} "

        f"{device1.model} "

        f"{device1.color}"

    )


    text2 = (

        f"{device2.device_type} "

        f"{device2.brand} "

        f"{device2.model} "

        f"{device2.color}"

    )


    vectorizer = TfidfVectorizer()


    vectors = vectorizer.fit_transform(
        [text1, text2]
    )


    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]


    return similarity * 100


# ==========================================
# IMAGE SIMILARITY
# ==========================================

def calculate_image_similarity(
    image1_path,
    image2_path
):

    try:

        image1 = cv2.imread(
            image1_path
        )

        image2 = cv2.imread(
            image2_path
        )


        if image1 is None or image2 is None:

            return 0


        image1 = cv2.resize(
            image1,
            (300, 300)
        )

        image2 = cv2.resize(
            image2,
            (300, 300)
        )


        image1 = cv2.cvtColor(
            image1,
            cv2.COLOR_BGR2GRAY
        )

        image2 = cv2.cvtColor(
            image2,
            cv2.COLOR_BGR2GRAY
        )


        difference = cv2.absdiff(
            image1,
            image2
        )


        difference_score = np.mean(
            difference
        )


        similarity = 100 - (
            difference_score / 255 * 100
        )


        return max(
            0,
            min(
                100,
                similarity
            )
        )


    except Exception:

        return 0


# ==========================================
# INTELLIGENT MATCH
# ==========================================

def calculate_intelligent_match(
    device1,
    device2,
    image_score
):

    device_type_score = (
        calculate_field_match(
            device1.device_type,
            device2.device_type
        )
    )


    brand_score = (
        calculate_field_match(
            device1.brand,
            device2.brand
        )
    )


    model_score = (
        calculate_field_match(
            device1.model,
            device2.model
        )
    )


    color_score = (
        calculate_field_match(
            device1.color,
            device2.color
        )
    )


    overall_score = (

        device_type_score * 0.30

        +

        brand_score * 0.25

        +

        model_score * 0.25

        +

        color_score * 0.10

        +

        image_score * 0.10

    )


    if device_type_score == 0:

        overall_score = min(
            overall_score,
            25.0
        )


    return {

        "device_type_score":
            round(device_type_score, 2),

        "brand_score":
            round(brand_score, 2),

        "model_score":
            round(model_score, 2),

        "color_score":
            round(color_score, 2),

        "image_score":
            round(image_score, 2),

        "overall_score":
            round(overall_score, 2)

    }


# ==========================================
# AI MATCHING
# ==========================================

@app.route(
    "/match/<int:device_id>"
)
def match_device(device_id):

    device = Device.query.get_or_404(
        device_id
    )


    if device.status == "LOST":

        opposite_status = "FOUND"

    else:

        opposite_status = "LOST"


    possible_devices = (
        Device.query
        .filter_by(
            status=opposite_status
        )
        .all()
    )


    matches = []


    original_image = os.path.join(
        app.config["UPLOAD_FOLDER"],
        device.image_filename
    )


    for other in possible_devices:

        other_image = os.path.join(
            app.config["UPLOAD_FOLDER"],
            other.image_filename
        )


        image_score = (
            calculate_image_similarity(
                original_image,
                other_image
            )
        )


        score_data = (
            calculate_intelligent_match(
                device,
                other,
                image_score
            )
        )


        matches.append({

            "device": other,

            **score_data

        })


    matches.sort(

        key=lambda item:
        item["overall_score"],

        reverse=True

    )


    return render_template(

        "matches.html",

        device=device,

        matches=matches

    )


# ==========================================
# CREATE RECOVERY CASE
# ==========================================

@app.route(
    "/claim/<int:lost_device_id>/<int:found_device_id>",
    methods=["GET", "POST"]
)
@login_required
def claim_device(
    lost_device_id,
    found_device_id
):

    user = User.query.get(
        session["user_id"]
    )


    lost_device = Device.query.get_or_404(
        lost_device_id
    )

    found_device = Device.query.get_or_404(
        found_device_id
    )


    if lost_device.status != "LOST":

        return (
            "Invalid lost-device report."
        )


    if found_device.status != "FOUND":

        return (
            "Invalid found-device report."
        )


    if request.method == "POST":

        reason = request.form.get(
            "reason",
            ""
        ).strip()


        if not reason:

            return (
                "Please explain why you "
                "believe this is your device."
            )


        case_code = (
            "RC-"
            + secrets.token_hex(4).upper()
        )


        new_case = RecoveryCase(

            case_code=case_code,

            lost_device_id=lost_device.id,

            found_device_id=found_device.id,

            requester_name=user.name,

            requester_email=user.email,

            requester_phone=user.phone,

            reason=reason,

            status="PENDING"

        )


        db.session.add(
            new_case
        )

        db.session.commit()


        return render_template(

            "claim_success.html",

            recovery_case=new_case,

            lost_device=lost_device,

            found_device=found_device

        )


    return render_template(

        "claim.html",

        lost_device=lost_device,

        found_device=found_device

    )


# ==========================================
# MY REPORTS
# ==========================================

@app.route("/my-reports")
@login_required
def my_reports():

    user = User.query.get(
        session["user_id"]
    )


    contacts = DeviceContact.query.filter_by(
        email=user.email
    ).all()


    device_ids = [

        contact.device_id

        for contact in contacts

    ]


    if device_ids:

        reports = (

            Device.query

            .filter(
                Device.id.in_(device_ids)
            )

            .order_by(
                Device.id.desc()
            )

            .all()

        )

    else:

        reports = []


    return render_template(

        "my_reports.html",

        reports=reports

    )


# ==========================================
# MY RECOVERY CASES
# ==========================================

@app.route("/my-cases")
@login_required
def my_cases():

    user = User.query.get(
        session["user_id"]
    )


    cases = (

        RecoveryCase.query

        .filter_by(
            requester_email=user.email
        )

        .order_by(
            RecoveryCase.id.desc()
        )

        .all()

    )


    return render_template(

        "my_cases.html",

        cases=cases

    )


# ==========================================
# CASE DETAILS
# ==========================================

@app.route("/case/<int:case_id>")
@login_required
def case_details(case_id):

    recovery_case = RecoveryCase.query.get_or_404(
        case_id
    )


    lost_device = Device.query.get(
        recovery_case.lost_device_id
    )

    found_device = Device.query.get(
        recovery_case.found_device_id
    )


    found_contact = DeviceContact.query.filter_by(
        device_id=recovery_case.found_device_id
    ).first()


    return render_template(

        "case_details.html",

        recovery_case=recovery_case,

        lost_device=lost_device,

        found_device=found_device,

        found_contact=found_contact

    )


# ==========================================
# ADMIN LOGIN
# ==========================================

@app.route(
    "/admin/login",
    methods=["GET", "POST"]
)
def admin_login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        )

        password = request.form.get(
            "password",
            ""
        )


        if (

            username == ADMIN_USERNAME

            and

            password == ADMIN_PASSWORD

        ):

            session[
                "admin_logged_in"
            ] = True


            return redirect(
                url_for(
                    "admin_dashboard"
                )
            )


        return render_template(

            "admin_login.html",

            error=
                "Invalid username or password."

        )


    return render_template(
        "admin_login.html"
    )


# ==========================================
# ADMIN LOGOUT
# ==========================================

@app.route("/admin/logout")
def admin_logout():

    session.pop(
        "admin_logged_in",
        None
    )


    return redirect(
        url_for(
            "admin_login"
        )
    )


# ==========================================
# ADMIN DASHBOARD
# ==========================================

@app.route(
    "/admin/dashboard"
)
@admin_required
def admin_dashboard():

    total_devices = (
        Device.query.count()
    )


    lost_count = (
        Device.query

        .filter_by(
            status="LOST"
        )

        .count()

    )


    found_count = (
        Device.query

        .filter_by(
            status="FOUND"
        )

        .count()

    )


    pending_cases = (
        RecoveryCase.query

        .filter_by(
            status="PENDING"
        )

        .count()

    )


    approved_cases = (
        RecoveryCase.query

        .filter_by(
            status="APPROVED"
        )

        .count()

    )


    rejected_cases = (
        RecoveryCase.query

        .filter_by(
            status="REJECTED"
        )

        .count()

    )


    recovered_cases = (
        RecoveryCase.query

        .filter_by(
            status="RECOVERED"
        )

        .count()

    )


    cases = (
        RecoveryCase.query

        .order_by(
            RecoveryCase.id.desc()
        )

        .all()

    )


    return render_template(

        "admin_dashboard.html",

        total_devices=total_devices,

        lost_count=lost_count,

        found_count=found_count,

        pending_cases=pending_cases,

        approved_cases=approved_cases,

        rejected_cases=rejected_cases,

        recovered_cases=recovered_cases,

        cases=cases

    )


# ==========================================
# ADMIN UPDATE CASE STATUS
# ==========================================

@app.route(
    "/admin/case/<int:case_id>/<action>"
)
@admin_required
def admin_update_case(
    case_id,
    action
):

    recovery_case = (
        RecoveryCase.query.get_or_404(
            case_id
        )
    )


    if action == "approve":

        recovery_case.status = "APPROVED"


    elif action == "reject":

        recovery_case.status = "REJECTED"


    elif action == "recover":

        recovery_case.status = "RECOVERED"


    else:

        return "Invalid admin action."


    db.session.commit()


    return redirect(

        url_for(
            "admin_dashboard"
        )

    )


# ==========================================
# USER DASHBOARD
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    user = User.query.get(
        session["user_id"]
    )


    contacts = DeviceContact.query.filter_by(
        email=user.email
    ).all()


    my_device_ids = [

        contact.device_id

        for contact in contacts

    ]


    total_devices = len(
        my_device_ids
    )


    if my_device_ids:

        lost_count = Device.query.filter(
            Device.id.in_(my_device_ids),
            Device.status == "LOST"
        ).count()


        found_count = Device.query.filter(
            Device.id.in_(my_device_ids),
            Device.status == "FOUND"
        ).count()

    else:

        lost_count = 0
        found_count = 0


    pending_cases = (
        RecoveryCase.query

        .filter_by(
            requester_email=user.email,
            status="PENDING"
        )

        .count()
    )


    approved_cases = (
        RecoveryCase.query

        .filter_by(
            requester_email=user.email,
            status="APPROVED"
        )

        .count()
    )


    recovered_cases = (
        RecoveryCase.query

        .filter_by(
            requester_email=user.email,
            status="RECOVERED"
        )

        .count()
    )


    return render_template(

        "dashboard.html",

        total_devices=total_devices,

        lost_count=lost_count,

        found_count=found_count,

        pending_cases=pending_cases,

        approved_cases=approved_cases,

        recovered_cases=recovered_cases

    )


# ==========================================
# CREATE DATABASE TABLES
# ==========================================

with app.app_context():

    db.create_all()


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )