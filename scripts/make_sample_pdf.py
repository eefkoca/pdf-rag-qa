"""Build the sample document data/northbridge_handbook.pdf.

Northbridge University does not exist: every name, number and rule below is invented,
so the evaluation can check answers against a document no language model has seen.
Run:  python scripts/make_sample_pdf.py
"""

from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

TITLE = "Northbridge University Student Handbook"
SUBTITLE = "A fictional handbook used to test retrieval-augmented generation."

SECTIONS = [
    ("Library services",
     "The main library opens at 8 AM and closes at 10 PM from Monday to Friday. On Saturdays it opens at 10 AM "
     "and closes at 6 PM, and it is closed on Sundays. Undergraduate students can borrow up to eight books for "
     "three weeks, while postgraduate students can borrow up to fifteen books. A late return costs 50 cents per "
     "book per day. Group study rooms on the second floor can be booked online for a maximum of two hours."),
    ("Examinations",
     "The midterm examination counts for 35 percent of the course grade and the final examination counts for "
     "50 percent. The remaining 15 percent comes from weekly quizzes. Students must bring their student card to "
     "every examination. Anyone who arrives more than 30 minutes late is not allowed to enter the examination "
     "hall. Examination results are published on the student portal within ten working days."),
    ("Grading and transcripts",
     "Course grades range from AA to FF. A grade of DD or higher is a pass. The cumulative grade point average "
     "needed to graduate with honours is 3.00, and 3.50 is needed for high honours. Official transcripts are "
     "issued by the Registrar's Office in Building C and cost 5 euros each. Students can request a grade review "
     "within five days of the results being published."),
    ("Attendance",
     "Students must attend at least 70 percent of lectures and 80 percent of laboratory sessions in every "
     "course. A student who misses more than this receives the grade NA and cannot sit the final examination. "
     "Medical reports must be submitted to the faculty office within three days of the absence."),
    ("Computer laboratories",
     "The faculty has four computer laboratories with 40 computers each, so 160 computers in total. The "
     "laboratories open at 9 AM and close at 9 PM on weekdays. Every computer has Python, Java and a "
     "database server installed. Food and drinks are not permitted in the laboratories. Each student has 20 GB "
     "of personal network storage."),
    ("Student support office",
     "The student support office is located in Building B, room 104. It is open from 8:30 AM to 5 PM on "
     "weekdays. Students can get help with registration, course selection and scholarship applications. "
     "Academic advisers meet students by appointment, which can be booked by email at support@northbridge.example."),
    ("Accommodation",
     "Northbridge University has three student residences: Oak Hall, Maple Hall and Cedar Hall. A single room "
     "costs 320 euros per month and a shared room costs 210 euros per month. First-year students have priority "
     "for rooms. Applications for the next academic year open on 1 June. Quiet hours in all residences are "
     "from 11 PM to 7 AM."),
    ("Cafeteria",
     "The central cafeteria serves breakfast from 7:30 AM to 10 AM and lunch from 11:30 AM to 3 PM. A "
     "standard lunch menu costs 4 euros for students. Vegetarian and vegan options are available every day. "
     "Payment is made with the student card, which can be topped up at machines near the entrance."),
    ("Sports centre",
     "The sports centre has an indoor swimming pool, a fitness room and two basketball courts. It is open "
     "from 7 AM to 11 PM every day, including weekends. Membership is free for students, but towels cost "
     "1 euro to rent. The swimming pool is reserved for women-only sessions on Wednesday evenings."),
    ("Scholarships",
     "Students with a grade point average of 3.50 or higher receive a merit scholarship that covers 50 percent "
     "of the tuition fee. Need-based scholarships pay 400 euros per month for ten months. The scholarship "
     "application deadline is 15 October. Scholarships are reviewed every semester."),
    ("Academic integrity",
     "Plagiarism and cheating are serious offences. A first offence leads to a grade of FF in the course. A "
     "second offence leads to suspension for one semester. All written assignments are checked with "
     "plagiarism detection software. Using an AI tool is allowed only when the course instructor permits it "
     "and the use is declared in the assignment."),
    ("Graduation",
     "To graduate, a student must complete 240 ECTS credits and a 30-day summer internship. The graduation "
     "ceremony takes place every year in the first week of July. Each graduate may bring up to three guests "
     "to the ceremony. Diplomas are ready for collection six weeks after the ceremony."),
    ("IT services and Wi-Fi",
     "The campus Wi-Fi network is called NB-Campus and students sign in with their student number and "
     "portal password. The IT help desk is in the library basement and is open from 9 AM to 6 PM. Passwords "
     "must be changed every 180 days. Every student receives a free office software licence while enrolled."),
    ("Transport",
     "Free shuttle buses run between the city centre and the campus every 20 minutes from 7 AM to 9 PM. The "
     "last shuttle leaves the campus at 9 PM. Bicycle parking is available next to every faculty building. "
     "Students receive a 40 percent discount on the city tram with their student card."),
    ("Health centre",
     "The health centre is located next to the sports centre and is open from 8 AM to 6 PM on weekdays. "
     "Consultations with the campus doctor are free for students. A psychological counselling service is "
     "available, and appointments can be made at the reception. In an emergency, students should call the "
     "campus security number 5555."),
    ("International office",
     "The international office helps exchange students with visas, residence permits and orientation. "
     "Exchange students can spend one or two semesters abroad through partner universities. The orientation "
     "week for new international students starts two weeks before the autumn semester. English language "
     "courses are offered free of charge at levels B1 to C1."),
]


def build(path: Path) -> None:
    styles = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=20, alignment=TA_CENTER)
    heading = ParagraphStyle("h", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=14)
    body = ParagraphStyle("b", parent=styles["Normal"], fontName="Helvetica", fontSize=11, leading=15)

    def header(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 9)
        canvas.drawString(72, A4[1] - 40, TITLE)
        canvas.drawRightString(A4[0] - 72, 30, f"Page {doc.page}")
        canvas.restoreState()

    story = [Paragraph(TITLE, title), Paragraph(SUBTITLE, body), Spacer(1, 18)]
    for name, text in SECTIONS:
        story += [Paragraph(name, heading), Paragraph(text, body), Spacer(1, 10)]
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, topMargin=72, bottomMargin=60).build(
        story, onFirstPage=header, onLaterPages=header
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "northbridge_handbook.pdf"
    build(out)
    print(f"Wrote {out}")
