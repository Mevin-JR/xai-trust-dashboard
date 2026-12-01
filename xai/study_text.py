"""Participant-facing text: the single source for the app and for Appendices A-C of the ethics application.

Change wording here, then regenerate the appendix text (see ethics/ revisions), so the app and the approved
documents always say the same thing.
"""

RESEARCHER = "Mevin John Rejimon"
RESEARCHER_EMAIL = "x25101056@student.ncirl.ie"
SUPERVISOR = "Syed Safi Uddin Qadri"
SUPERVISOR_EMAIL = "SyedSafiUddin.Qadri@ncirl.ie"
WITHDRAW_DAYS = 7
RETENTION_YEARS = 5

STUDY_TITLE = "How do people judge AI loan decisions? Explainable AI and user trust"

# Appendix A: participant information sheet, as (heading, text) sections.
INFORMATION_SECTIONS = [
    ("Who is doing this study?",
     f"This study is part of an MSc in Artificial Intelligence research project at the National College of Ireland "
     f"(NCI), by {RESEARCHER} ({RESEARCHER_EMAIL}), supervised by {SUPERVISOR} ({SUPERVISOR_EMAIL})."),
    ("What is the study about?",
     "AI systems are increasingly used to help make decisions such as approving loans. This study looks at whether "
     "explanations of an AI system's decisions help people understand those decisions and decide how much to trust "
     "them."),
    ("What will I be asked to do?",
     "The study takes place online and takes about 15-20 minutes. You will see four loan applications, each "
     "assessed by an AI system, sometimes with an explanation (a chart or a few sentences). After each one you "
     "answer short questions about how much you trust and understand the system, and predict what it would decide "
     "for a new applicant. At the end you rank the types of explanation. The system's recommendations may be right "
     "or wrong. No knowledge of AI or finance is needed."),
    ("Who can take part?",
     "Anyone aged 18 or over who can read English."),
    ("Do I have to take part, and can I withdraw?",
     "No, taking part is voluntary. You can stop at any time, without giving a reason and without any penalty, by "
     "closing the page; answers from unfinished sessions are not analysed and are deleted. When you finish, you "
     f"will be shown a random participant code. If you change your mind within {WITHDRAW_DAYS} days, email that "
     f"code to {RESEARCHER_EMAIL} and all your answers will be deleted, without you giving a reason. After "
     f"{WITHDRAW_DAYS} days the answers are analysed and can no longer be withdrawn, because the code is the only "
     "way to find them."),
    ("What information is collected?",
     "Only your answers to the study questions, two background questions (your familiarity with AI and any "
     "experience of lending decisions) and an optional comment. You will not be asked for your name, email address "
     "or any other identifying details, and the study does not record your IP address or location. Your answers "
     "are stored under a random participant code that is not linked to you."),
    ("Where is my data stored, and who can see it?",
     "The study website is hosted by Streamlit Community Cloud (Snowflake Inc.). Your answers are sent over an "
     "encrypted connection to a database run by Supabase in the European Union, where they are stored encrypted. "
     "Only the researcher can access them, through a password-protected account. Like most websites, the hosting "
     "provider may keep standard technical logs (which can include IP addresses) under its own privacy policy; the "
     "researcher does not access or keep these. The data is handled in line with the EU General Data Protection "
     "Regulation (GDPR), the Irish Data Protection Acts and NCI's Data Protection Policy."),
    ("How long is my data kept?",
     "When data collection ends, the anonymous answers are moved from the online database to secure NCI storage "
     f"and the online copy is deleted. NCI keeps research data for {RETENTION_YEARS} years after the project ends, "
     "in line with its Research Data Retention Policy; after that it is permanently deleted."),
    ("Are there any risks or benefits?",
     "The risks are minimal. You will not be asked about your own finances. The loan applications are anonymised "
     "historical records from a public research dataset (Germany, 1994), not real current customers. Reading about "
     "loans could cause mild discomfort for someone with money worries; you can stop at any time, and the last "
     "page lists free support services. Because no identifying information is collected, the risk to your privacy "
     "is very low. There is no direct benefit to you, but your answers will help show how AI decisions can be made "
     "easier to understand."),
    ("What will happen to the results?",
     "Results will be reported in aggregate (for example, averages) in an MSc practicum report and a presentation "
     "for examiners. Optional comments may be quoted without any identifying detail. For a summary of the "
     f"findings, email {RESEARCHER_EMAIL}."),
    ("Questions or concerns",
     f"Contact the researcher ({RESEARCHER_EMAIL}) or the supervisor ({SUPERVISOR_EMAIL})."),
]

INFORMATION = "\n\n".join(f"**{heading}** {text}" for heading, text in INFORMATION_SECTIONS)

# Appendix B: consent statements shown on the first page.
CONSENT_STATEMENTS = [
    "I have read and understood the information about this study.",
    "I am aged 18 or over.",
    "I understand that taking part is voluntary and that I can stop at any time, without giving a reason, by "
    "closing the page.",
    "I understand that no identifying information is collected, and that my answers are stored under a random "
    "code in an encrypted database in the EU (Supabase), through a website hosted by Streamlit, and kept for "
    f"{RETENTION_YEARS} years in line with NCI policy before being deleted.",
    f"I understand that I can withdraw my answers within {WITHDRAW_DAYS} days of finishing by emailing my "
    "participant code (shown at the end) to the researcher, and that after that they can no longer be withdrawn.",
    "I understand that my anonymous answers will be used in an MSc report and presentation, and that optional "
    "comments may be quoted without any identifying detail.",
]
CONSENT_CHECKBOX = "I confirm all of the above and agree to take part."


# Appendix C: debriefing sheet shown after the last question.
def debrief(code: str) -> str:
    return f"""
This study compares four ways of presenting an AI system's loan decision: no explanation, a LIME explanation, a
SHAP explanation and a written plain-language explanation. It tests whether explanations change how much people
trust and understand the system. The order of the four parts was varied between participants so that the order
does not affect the results.

**Some of the system's recommendations you saw were wrong.** The applications were chosen on purpose to include
both correct and incorrect decisions, because trusting an AI system well means relying on it when it is right and
questioning it when it is wrong. The system is a research prototype and was not used to make any real lending
decisions.

**Your participant code is {code}.** Your answers are stored only under this code. If you want to withdraw them,
email this code to {RESEARCHER_EMAIL} within {WITHDRAW_DAYS} days and they will be deleted; no reason is needed.
Keep a note of it or take a screenshot. If you would like a summary of the results or have any questions, contact
{RESEARCHER_EMAIL}.

If thinking about loans or money has raised any concerns for you, free and confidential support is available from
MABS, the Money Advice and Budgeting Service (helpline 0818 07 2000, www.mabs.ie). If you are feeling distressed
for any reason, Samaritans are available 24 hours a day on 116 123.
"""


COMMENT_LABEL = "Anything else you would like to tell us? (optional; please do not include names or personal details)"

CLOSED = f"""
This study is not open yet. It will open once it has received ethical approval from the National College of
Ireland. Thank you for your interest. If you have any questions, contact {RESEARCHER_EMAIL}.
"""
