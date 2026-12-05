"""Makes your own HR handbook: data/handbook.md, plus a few sample questions in data/sample_qa.json.

    python data/generate.py --me your.email@example.com

The same email always gives the same handbook (we regenerate it to check your work), and every student's handbook
has different numbers: leave days, allowances, limits. Please don't edit the files this makes.
The company, its people and its policies are made up.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
CO = "Tarangini Softworks"
DOMAIN = "tarangini.example.com"
HOLIDAYS = [("1 January", "New Year's Day"), ("26 January", "Republic Day"), ("4 March", "Holi"),
            ("3 April", "Good Friday"), ("1 May", "May Day"), ("15 August", "Independence Day"),
            ("14 September", "Ganesh Chaturthi"), ("2 October", "Gandhi Jayanti"), ("20 October", "Dussehra"),
            ("8 November", "Diwali"), ("25 December", "Christmas")]
ALWAYS = {"Republic Day", "Independence Day", "Gandhi Jayanti"}
EXTRA_FLOATING = [("14 January", "Makar Sankranti / Pongal"), ("21 March", "Eid al-Fitr"), ("14 April", "Ambedkar Jayanti"),
                  ("27 May", "Bakrid"), ("24 November", "Guru Nanak Jayanti"), ("31 December", "New Year's Eve")]


def seed_of(text: str) -> int:
    return int(hashlib.sha256(text.strip().lower().encode()).hexdigest()[:12], 16)


def inr(n: int) -> str:
    """₹ in the Indian style: 150000 -> ₹1,50,000."""
    s = str(n)
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(([head] if head else []) + groups + [tail])


def values(email: str, salt: str = "") -> dict:
    """Every number in the handbook that differs from student to student."""
    rng = random.Random(seed_of(salt + email))
    c = rng.choice
    v = dict(
        weekly_hours=c([40, 42, 45]), core_end=c(["16:00", "16:30", "17:00"]), att_fix=c([3, 5, 7]),
        late_grace=c([10, 15, 20]), late_count=c([3, 4, 5]), compoff_days=c([30, 45, 60]),
        night_allowance=c([300, 400, 500]), hr_sla=c([2, 3]),
        leave_notice=c([5, 7, 10]), casual=c([6, 7, 8]), casual_run=c([2, 3]), earned=c([15, 18, 21, 24]),
        el_carry=c([20, 30, 35, 40]), el_encash=c([10, 15, 20]), sick=c([8, 9, 11, 12]), sick_cert=c([2, 3]),
        maternity=c([26, 28, 30]), paternity=c([5, 7, 10]), bereavement=c([3, 4, 5]), marriage=c([3, 5, 7]),
        lwp=c([30, 45, 60]),
        wfh_days=c([2, 3]), anchor=c(["Tuesday", "Wednesday", "Thursday", "Friday"]), wfh_new=c([2, 4]),
        remote_weeks=c([4, 6, 8]), internet=c([500, 750, 1000, 1200]), other_city_days=c([15, 20, 30]),
        chair=c([5000, 6000, 8000]),
        travel_notice=c([7, 10, 14]), city_uplift=c([15, 20, 25]), intl_da=c([60, 75, 90]),
        flight_km=c([500, 600, 800]), car_rate=c([10, 12, 14]), bike_rate=c([4, 5, 6]),
        claim_days=c([30, 45, 60]), reimb_days=c([7, 10, 15]), receipt_min=c([200, 250, 300, 500]),
        no_receipt_cap=c([1000, 1500]), meal_limit=c([1000, 1200, 1500, 2000]), mobile=c([600, 800, 1000]),
        learning=c([25000, 30000, 40000, 50000]), learning_bond=c([6, 9, 12]), team_event=c([1000, 1500, 2000]),
        notice_prob=c([15, 30]), notice_conf=c([45, 60, 90]), fnf_days=c([30, 45]),
        ram=c([8, 16]), laptop_years=c([3, 4, 5]), damage_pct=c([25, 50]), loss_hours=c([12, 24, 48]),
        buyback_pct=c([10, 20]), pwd_days=c([60, 90]),
        floating=c([2, 3]), float_notice=c([7, 14]),
        health_lakh=c([3, 4, 5, 7]), parent_lakh=c([2, 3]), life_multiple=c([2, 3]), accident_lakh=c([10, 20]),
        checkup_age=c([35, 40]), eap_sessions=c([6, 8]),
        gift_limit=c([1000, 2000, 2500, 3000]), probation=c([3, 6]), prob_ext=c([2, 3]),
        appraisal_month=c(["April", "July", "October"]), referral=c([20000, 25000, 30000, 40000]),
        referral_months=c([3, 6]), fire_drills=c([2, 4]),
        training_hours=c([24, 32, 40]), ijp_months=c([12, 18]), card_fee=c([300, 500]),
        deputation=c([8000, 10000, 12000]), deputation_days=c([30, 45]), pf_pct=12, basic_pct=c([40, 50]),
        join_bonus_months=c([6, 12]), letter_days=c([2, 3, 5]),
    )
    v["dev_ram"] = v["ram"] * 2
    v["buyback_years"] = v["laptop_years"] - 1
    v["notice_mgr"] = c([n for n in (90, 120) if n != v["notice_conf"]])
    v["accrual"] = f"{v['earned'] / 12:g}"
    v["health_cover"], v["parent_cover"] = v["health_lakh"] * 100000, v["parent_lakh"] * 100000
    v["accident"] = v["accident_lakh"] * 100000
    # the superseded (old) values always differ from the current ones
    v["old_wfh"] = c([n for n in (2, 3, 4) if n != v["wfh_days"]])
    v["old_carry"] = c([n for n in (25, 45, 60) if n != v["el_carry"]])
    v["old_mobile"] = c([n for n in (500, 700, 1200) if n != v["mobile"]])
    v["old_notice"] = c([n for n in (30, 75) if n not in (v["notice_conf"], v["notice_prob"])])
    da, hotel = c([600, 700, 800]), c([2500, 3000, 3500])
    da_step, hotel_step = c([200, 250, 300]), c([1000, 1500])
    v["grades"] = [(f"G{i + 1}", who, da + i * da_step, hotel + i * hotel_step) for i, who in enumerate(
        ["Associates and interns", "Senior associates", "Leads and specialists", "Managers and above"])]
    for g, _, d, h in v["grades"]:
        v[f"da_{g.lower()}"], v[f"hotel_{g.lower()}"] = d, h
    fixed = [h for h in HOLIDAYS if h[1] in ALWAYS]
    fixed += rng.sample([h for h in HOLIDAYS if h[1] not in ALWAYS], c([6, 7, 8]))
    v["fixed_holidays"] = [h for h in HOLIDAYS if h in fixed]
    v["floating_list"] = [h for h in HOLIDAYS if h not in fixed] + EXTRA_FLOATING
    v["n_fixed"] = len(fixed)
    return v


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def chapters(v: dict) -> list[tuple[str, str, str, list[tuple[str, str, str]]]]:
    """(number, title, chapter intro, [(section id, section title, body)])."""
    grade_table = table(["Grade", "Who", "Daily allowance", "Hotel limit per night"],
                        [[g, who, inr(d), inr(h)] for g, who, d, h in v["grades"]])
    notice_table = table(["Status", "Notice period"], [
        ["On probation", f"{v['notice_prob']} days"],
        ["Confirmed employee (grades G1 to G3)", f"{v['notice_conf']} days"],
        ["Manager (grade G4)", f"{v['notice_mgr']} days"]])
    holiday_table = table(["Date (2026)", "Holiday"], [list(h) for h in v["fixed_holidays"]])
    floating_table = table(["Date (2026)", "Floating holiday"], [list(h) for h in v["floating_list"]])
    insurance_table = table(["Cover", "Who is covered", "Amount", "Who pays"], [
        ["Group health insurance", "You, your spouse, up to two children", f"{inr(v['health_cover'])} per family per year", "Company"],
        ["Parents' health insurance", "Parents or parents-in-law", f"{inr(v['parent_cover'])} per year", "You"],
        ["Term life insurance", "You", f"{v['life_multiple']} times annual fixed salary", "Company"],
        ["Personal accident insurance", "You", inr(v["accident"]), "Company"]])
    return [
        ("1", "Introduction", f"Welcome to {CO}. This chapter explains what the handbook is and how to use it.", [
            ("1.1", "About this handbook",
             f"This handbook sets out the people policies of {CO} Private Limited (\"the company\"). It is version 7.2 "
             f"and applies from 1 April 2026. It replaces all earlier versions of the handbook, and all circulars and "
             f"emails on the same topics.\n\nThe People team (HR) owns the handbook and reviews it once a year, in "
             f"January. Changes during the year are announced on the HR portal and added to the next version. If a "
             f"policy in this handbook and an older circular say different things, this handbook applies."),
            ("1.2", "Who the policies apply to",
             "These policies apply to all permanent employees in India, in every office and when working from home. "
             "Interns and fixed-term consultants follow the same rules unless a section says otherwise.\n\nContract "
             "staff supplied by agencies follow their agency's rules, except for the code of conduct in chapter 12, "
             "which applies to everyone who works with us. Employees on deputation to a client site also follow the "
             "client's site rules, such as security checks and working hours, where these are stricter."),
            ("1.3", "How to read this handbook",
             "Each policy has a section number, such as 4.2. Please quote the section number when you write to HR, as "
             "it helps us answer faster.\n\nSome policies changed in 2025. The old versions are kept in Appendix A only "
             "for reference: they are superseded and must not be used. Where a section lists an exception, the "
             "exception applies only to the cases it names. Amounts are in Indian rupees unless a section says "
             "otherwise. Days means calendar days unless a section says working days."),
            ("1.4", "Contacting HR",
             f"You can reach HR through a ticket on the HR portal, which is the fastest route, or by email at "
             f"people@{DOMAIN}. HR aims to answer tickets within {v['hr_sla']} working days.\n\nFor urgent matters, "
             f"such as an accident while travelling, call the HR helpline at any hour. Your HR partner's name is shown "
             f"on your profile page on the HR portal."),
        ]),
        ("2", "Working hours and attendance", "This chapter covers when we work and how attendance is recorded.", [
            ("2.1", "Office hours",
             f"The standard working week is Monday to Friday, {v['weekly_hours']} hours a week. Core hours are 10:00 to "
             f"{v['core_end']}: everyone should be available for meetings during core hours, whether in the office or "
             f"at home.\n\nOutside core hours you can plan your day with your team. Saturdays and Sundays are weekly "
             f"offs, except for teams that run a support rota (see 2.4 and 2.5). A one-hour meal break is included in "
             f"the working day."),
            ("2.2", "Recording attendance",
             f"Mark your attendance on the HR portal every working day, including days when you work from home. If you "
             f"forget, you can correct it yourself within {v['att_fix']} days; after that your manager must approve "
             f"the correction.\n\nAttendance records are used for payroll, so days with no attendance and no approved "
             f"leave may be treated as leave without pay."),
            ("2.3", "Late arrival",
             f"A grace period of {v['late_grace']} minutes applies to the start of core hours. Arriving later than the "
             f"grace period counts as a late mark. Every {v['late_count']} late marks in a calendar month count as half "
             f"a day of casual leave.\n\nLate marks caused by a transport strike or very heavy rain are removed when the "
             f"city administration announces the disruption."),
            ("2.4", "Weekend work and compensatory off",
             f"If your manager asks you to work on a weekly off or a public holiday, you earn one compensatory off day "
             f"for each full day worked. A compensatory off must be used within {v['compoff_days']} days, or it "
             f"lapses.\n\nHalf a day worked earns half a compensatory off. Managers must approve weekend work in "
             f"advance on the HR portal; weekend work without approval does not earn a compensatory off."),
            ("2.5", "Night shifts",
             f"Employees on the night support rota (22:00 to 06:00) receive a night shift allowance of "
             f"{inr(v['night_allowance'])} per night, paid with the salary.\n\nThe company arranges a cab home for women "
             f"employees whose shift ends after 20:00. Night shift employees may not be scheduled for more than five "
             f"nights in a row."),
        ]),
        ("3", "Leave: general rules", "This chapter covers rules that apply to every kind of leave. Chapter 4 "
                                      "describes each kind of leave.", [
            ("3.1", "The leave year",
             "The leave year runs from 1 January to 31 December. Leave balances are shown on the HR portal and are "
             "updated on the first working day of each month.\n\nEmployees who join during the year receive leave in "
             "proportion to the months left in the year. Balances are rounded to the nearest half day."),
            ("3.2", "Applying for leave",
             f"Apply for every kind of leave on the HR portal before you take it, except sick leave and bereavement "
             f"leave, which you can apply for when you return. For planned leave of more than three days, apply at least "
             f"{v['leave_notice']} working days in advance.\n\nYour manager should approve or reject a request within "
             f"two working days. A request that is neither approved nor rejected within five working days is treated "
             f"as approved."),
            ("3.3", "Combining different kinds of leave",
             "Casual leave cannot be combined with earned leave. The exception is a public holiday or weekly off "
             "falling between them, which does not break the rule.\n\nSick leave can be combined with earned leave "
             "when a medical certificate is provided. Weekly offs and public holidays that fall inside a block of "
             "earned leave are not counted as leave."),
            ("3.4", "Cancelling or changing leave",
             "You can cancel approved leave on the HR portal at any time before it starts. If you return early from "
             "leave, ask your manager to update the leave record, so that the unused days come back to your "
             "balance.\n\nIf you fall ill during earned leave, the days of illness can be changed to sick leave when "
             "you upload a medical certificate."),
        ]),
        ("4", "Kinds of leave", "Each section below describes one kind of leave. The general rules in chapter 3 apply "
                                "to all of them.", [
            ("4.1", "Casual leave",
             f"Every employee gets {v['casual']} days of casual leave (CL) in a leave year. Casual leave is for short "
             f"personal needs, such as a family function or an errand that cannot wait.\n\nYou can take at most "
             f"{v['casual_run']} days of casual leave at a stretch. Unused casual leave lapses on 31 December: it "
             f"cannot be carried forward or encashed. Interns get half the casual leave of employees."),
            ("4.2", "Earned leave",
             f"Every employee gets {v['earned']} days of earned leave (EL) in a leave year. Earned leave builds up at "
             f"{v['accrual']} days for each completed month of service.\n\nYou can carry forward up to "
             f"{v['el_carry']} days of unused earned leave into the next leave year; anything above that lapses on 31 "
             f"December. When you leave the company, up to {v['el_encash']} days of unused earned leave are paid out at "
             f"your basic salary.\n\nEarned leave can be taken only after you complete probation. The exception is a "
             f"medical emergency, when HR may allow earned leave during probation."),
            ("4.3", "Sick leave",
             f"Every employee gets {v['sick']} days of sick leave (SL) in a leave year. Sick leave is for your own "
             f"illness or injury.\n\nIf you are on sick leave for more than {v['sick_cert']} days in a row, you must "
             f"upload a medical certificate from a registered doctor. Unused sick leave lapses at the end of the year "
             f"and is never paid out. Sick leave can also be used to care for your child under ten years of age who is "
             f"unwell."),
            ("4.4", "Maternity leave",
             f"Women employees with at least 80 days of service get {v['maternity']} weeks of paid maternity leave for "
             f"each of the first two children. From the third child onwards, maternity leave is 12 weeks.\n\nUp to "
             f"eight weeks can be taken before the expected date of delivery. Employees adopting a child below three "
             f"months of age get 12 weeks of adoption leave."),
            ("4.5", "Paternity leave",
             f"Male employees get {v['paternity']} working days of paid paternity leave for the birth or adoption of a "
             f"child.\n\nPaternity leave must be taken within six months of the birth or adoption, in one or two "
             f"blocks. It does not reduce your earned leave balance."),
            ("4.6", "Bereavement leave",
             f"If a member of your immediate family dies, you get {v['bereavement']} days of paid bereavement leave. "
             f"Immediate family means spouse, children, parents, parents-in-law, brothers and sisters.\n\nYou may apply "
             f"for bereavement leave after you return. For the death of a grandparent, one day of bereavement leave is "
             f"allowed."),
            ("4.7", "Marriage leave",
             f"You get {v['marriage']} days of paid leave for your own marriage. Marriage leave can be taken once while "
             f"you work with the company, within three months of the wedding date.\n\nPlease attach a copy of the "
             f"invitation or the marriage certificate to the request."),
            ("4.8", "Leave without pay",
             f"When you have no leave left, your manager and department head may approve leave without pay (LWP) of up "
             f"to {v['lwp']} days in a leave year. Salary for LWP days is deducted in the next payroll.\n\nLWP of more "
             f"than {v['lwp']} days needs approval from the head of HR. LWP does not count as service for earned leave "
             f"or gratuity."),
            ("4.9", "Leave during the notice period",
             "Earned leave cannot be taken during the notice period, and the notice period is not shortened by any "
             "leave balance. The exception is sick leave supported by a medical certificate.\n\nUnused earned leave is "
             "paid out in the full and final settlement, as described in 4.2 and 8.3."),
        ]),
        ("5", "Hybrid work and working from home", "This chapter explains when you can work from home and what the "
                                                   "company provides for it.", [
            ("5.1", "Hybrid work policy",
             f"This policy applies from 1 April 2025 and replaces the 2023 policy in Appendix A.1.\n\nYou may work "
             f"from home up to {v['wfh_days']} days a week, but not on the anchor day, {v['anchor']}, when everyone "
             f"comes to the office. On all other days you work from the office. Record your work-from-home days on the "
             f"HR portal by the previous evening.\n\nUnused work-from-home days do not carry over to the next week. New "
             f"joiners work from the office for their first {v['wfh_new']} weeks."),
            ("5.2", "Working fully remotely for a time",
             f"In special cases, such as your own illness, a family emergency or the late stage of a pregnancy, you can "
             f"work fully from home for up to {v['remote_weeks']} weeks in a calendar year.\n\nYou need approval from "
             f"your manager and HR. Longer periods are decided case by case by the head of HR."),
            ("5.3", "Home internet allowance",
             f"Employees who work from home at least one day a week receive a home internet allowance of "
             f"{inr(v['internet'])} per month, paid with the salary. No bills are needed.\n\nThe allowance stops when you "
             f"move to full-time office work."),
            ("5.4", "Working from another city",
             f"You may work from a city other than your base location for up to {v['other_city_days']} working days in "
             f"a calendar year, for example to be with family. Tell your manager a week in advance and record the "
             f"location on the HR portal.\n\nWorking from outside India is not allowed, because of tax and data "
             f"protection rules."),
            ("5.5", "Equipment and safety at home",
             f"Use the company laptop on a secure home network; public Wi-Fi is allowed only with the company VPN. You "
             f"may claim up to {inr(v['chair'])} once for an office chair or desk for your home, with a receipt.\n\nNever "
             f"leave a company laptop unattended in a public place."),
        ]),
        ("6", "Business travel", "This chapter covers travel for work. Travel between your home and your usual office "
                                 "is not business travel.", [
            ("6.1", "Planning and booking travel",
             f"All business travel must be approved by your manager on the HR portal and booked through the travel "
             f"desk. Book at least {v['travel_notice']} days before the trip so that we get good fares.\n\nTickets you "
             f"book yourself are reimbursed only when the travel desk confirms it could not book them."),
            ("6.2", "Domestic travel allowances",
             f"For travel inside India, you receive a daily allowance for food and local costs, and the company pays "
             f"your hotel up to a limit per night. The limits depend on your grade:\n\n{grade_table}\n\nIn Mumbai, "
             f"Delhi and Bengaluru, the hotel limits above are {v['city_uplift']}% higher. The daily allowance is paid "
             f"for each night away from your base location. Day trips with no overnight stay get half the daily "
             f"allowance."),
            ("6.3", "International travel",
             f"For travel outside India, the daily allowance is {v['intl_da']} US dollars per day, for all grades. "
             f"Hotels are booked by the travel desk.\n\nInternational trips need approval from your department head as "
             f"well as your manager. The company pays for visas and travel insurance."),
            ("6.4", "Class of travel",
             f"Trains: AC 2-tier for all grades. Flights: economy class for journeys over {v['flight_km']} km; for "
             f"shorter journeys, use the train unless your manager approves a flight.\n\nGrade G4 may fly business "
             f"class on international flights of more than eight hours."),
            ("6.5", "Local travel and your own vehicle",
             f"When you use your own vehicle for office work, you can claim a fixed rate per kilometre:\n\n"
             f"- Own car: {inr(v['car_rate'])} per km.\n"
             f"- Two-wheeler: {inr(v['bike_rate'])} per km.\n"
             f"- Taxi or auto-rickshaw: the actual fare, with a receipt.\n\n"
             f"Travel between your home and your usual office is not office work and cannot be claimed."),
            ("6.6", "Emergencies while travelling",
             "If you are injured or fall ill while travelling, call the HR helpline first. The accident insurance in "
             "11.4 covers you from the moment you leave home until you return.\n\nIf you lose your ticket or "
             "documents, the travel desk will rebook and the cost is not charged to you."),
        ]),
        ("7", "Expenses and allowances", "This chapter covers money you spend for work and the monthly allowances.", [
            ("7.1", "Claiming expenses",
             f"Submit expense claims on the HR portal within {v['claim_days']} days of spending the money. Claims "
             f"submitted later are rejected unless your department head approves them.\n\nApproved claims are paid "
             f"into your salary account within {v['reimb_days']} working days."),
            ("7.2", "Receipts",
             f"Attach a receipt for every expense of {inr(v['receipt_min'])} or more. Smaller expenses can be "
             f"claimed without a receipt, up to {inr(v['no_receipt_cap'])} a month.\n\nPhotos of receipts are accepted; "
             f"keep the originals for six months."),
            ("7.3", "Client meals and entertainment",
             f"When you take a client or partner out for a meal, the company pays up to {inr(v['meal_limit'])} per "
             f"person, including taxes and tips. Alcohol is not reimbursed.\n\nWrite the names of the guests and the "
             f"business purpose on the claim."),
            ("7.4", "Mobile phone allowance",
             f"From 1 April 2025, employees receive a mobile phone allowance of {inr(v['mobile'])} per month with their "
             f"salary. No bills are needed.\n\nThis replaces the older bill-based reimbursement in Appendix A.3."),
            ("7.5", "Learning and certifications",
             f"The company pays up to {inr(v['learning'])} per employee in a financial year for courses and "
             f"certification exams linked to your role. Get your manager's approval before you enrol.\n\nIf you leave "
             f"the company within {v['learning_bond']} months of a paid certification, you repay its cost in your full "
             f"and final settlement."),
            ("7.6", "Team events",
             f"Each team gets {inr(v['team_event'])} per person every quarter for a team outing or celebration. The "
             f"money cannot be carried to the next quarter."),
        ]),
        ("8", "Notice period and leaving the company", "This chapter covers resignation, the notice period and your "
                                                       "last day.", [
            ("8.1", "Notice period",
             f"When you resign, or when the company ends your employment, the notice period depends on your status:\n\n"
             f"{notice_table}\n\nThe notice period is counted in calendar days from the day after HR receives your "
             f"resignation on the HR portal."),
            ("8.2", "Early release and buyout",
             "Your manager may release you before the end of the notice period if your handover is complete. You may "
             "also buy out the remaining notice period by paying your basic salary for the days not served.\n\nThe "
             "company decides; early release is not a right."),
            ("8.3", "Full and final settlement",
             f"Your full and final (F&F) settlement is paid within {v['fnf_days']} days of your last working day. It "
             f"includes salary for days worked, the earned leave payout (see 4.2) and any approved claims, less any "
             f"amounts you owe the company.\n\nYour relieving letter and experience letter are issued with the "
             f"settlement."),
            ("8.4", "Returning company property",
             "On your last working day, return your laptop, ID card, access cards and any other company property to "
             "the IT desk.\n\nThe cost of property not returned is deducted from your full and final settlement."),
            ("8.5", "Exit interview",
             "HR invites every leaving employee to an exit interview in the last week. Your answers are confidential "
             "and used only to improve the workplace."),
        ]),
        ("9", "Laptops and IT", "This chapter covers the equipment the company gives you and how to look after it.", [
            ("9.1", "Your laptop",
             f"Every employee gets a company laptop on the first day. The standard laptop has {v['ram']} GB of memory; "
             f"software engineers and data roles get {v['dev_ram']} GB.\n\nInterns get a laptop from the shared pool, "
             f"which they return at the end of the internship."),
            ("9.2", "Laptop replacement",
             f"Laptops are replaced every {v['laptop_years']} years. A laptop is replaced earlier if it fails and the "
             f"repair would cost more than half the price of a new one.\n\nRaise a replacement request on the IT "
             f"portal; the IT desk usually swaps the laptop within five working days."),
            ("9.3", "Lost, stolen or damaged laptops",
             f"Report a lost or stolen laptop to the IT desk within {v['loss_hours']} hours, and file a police report "
             f"for a theft.\n\nIf a laptop is damaged through carelessness, you pay {v['damage_pct']}% of the repair "
             f"cost. Damage from normal use is repaired free of charge."),
            ("9.4", "Personal devices",
             "You may read work email and chat on your personal phone after installing the company's device "
             "management app.\n\nPersonal laptops must never be used for client work or to store company data."),
            ("9.5", "Buying your old laptop",
             f"When a laptop is due for replacement, or when you leave the company, you may buy it if it is more than "
             f"{v['buyback_years']} years old. The price is {v['buyback_pct']}% of the original cost.\n\nIT erases all "
             f"company data before the sale."),
            ("9.6", "Software and passwords",
             f"Install software only from the company software centre. Never share your password, not even with IT "
             f"staff.\n\nPasswords must be changed every {v['pwd_days']} days and must have at least 12 characters."),
        ]),
        ("10", "Holidays", "This chapter lists the holidays for 2026.", [
            ("10.1", "Public holidays in 2026",
             f"There are {v['n_fixed']} fixed public holidays in 2026. The office is closed on these days:\n\n{holiday_table}\n\nIf a "
             f"public holiday falls on a Saturday or Sunday, no extra day off is given. The exception is employees on "
             f"the weekend support rota, who earn a compensatory off as described in 2.4."),
            ("10.2", "Floating holidays",
             f"In addition to the public holidays, you may choose {v['floating']} floating holidays in the year from "
             f"the list below. Tell your manager at least {v['float_notice']} days before taking a floating holiday.\n\n"
             f"{floating_table}\n\nFloating holidays not taken by 31 December lapse."),
            ("10.3", "Regional holidays",
             "Offices in different states may add holidays required by state law. Each office publishes its list on "
             "the HR portal in December for the next year."),
        ]),
        ("11", "Insurance and health", f"This chapter covers insurance and health benefits. In short:\n\n"
                                       f"{insurance_table}", [
            ("11.1", "Group health insurance",
             f"Every employee is covered by the group health insurance policy from the day of joining. The policy "
             f"covers you, your spouse and up to two children.\n\nThe sum insured is {inr(v['health_cover'])} per "
             f"family per year. Hospital bills are settled directly with network hospitals; at other hospitals you pay "
             f"first and claim within 30 days."),
            ("11.2", "Cover for parents",
             f"You may add your parents or parents-in-law to a separate parents' policy, with a sum insured of "
             f"{inr(v['parent_cover'])} per year.\n\nThe premium for the parents' policy is paid by you, through a "
             f"salary deduction."),
            ("11.3", "Life insurance",
             f"The company buys term life insurance for every employee, worth {v['life_multiple']} times the annual "
             f"fixed salary (CTC). The cover is free for you and ends on your last working day."),
            ("11.4", "Accident insurance",
             f"Personal accident insurance covers every employee for {inr(v['accident'])} against death or permanent "
             f"disability from an accident, at any time and anywhere in the world."),
            ("11.5", "Annual health check-up",
             f"Employees aged {v['checkup_age']} or above can have a free annual health check-up at a partner clinic. "
             f"Younger employees can book the same check-up at a discounted price.\n\nBook it through the HR portal."),
            ("11.6", "Employee assistance programme",
             f"Free and confidential counselling is available to you and your family, by phone or video, at any hour. "
             f"Up to {v['eap_sessions']} sessions a year are free."),
        ]),
        ("12", "Code of conduct", "This code applies to everyone who works with us, including contract staff.", [
            ("12.1", "Gifts and hospitality",
             f"You may accept a gift from a client, vendor or partner only if it is worth {inr(v['gift_limit'])} or "
             f"less. Gifts worth more must be declared to HR within seven days, and are usually returned politely.\n\n"
             f"Cash, vouchers and gift cards must never be accepted, whatever the amount."),
            ("12.2", "Conflicts of interest and outside work",
             "Tell your manager about any situation where your personal interest may conflict with the company's, "
             "such as a relative working for a vendor.\n\nPaid outside work, including freelancing, needs written "
             "approval from HR. Work for charities and teaching on weekends is allowed if it does not compete with the "
             "company."),
            ("12.3", "Harassment and the Internal Committee",
             "The company does not tolerate harassment of any kind. Complaints of sexual harassment go to the Internal "
             "Committee (IC) and should be made within three months of the incident.\n\nAll complaints are handled "
             "confidentially, and nobody may be punished for making a complaint in good faith."),
            ("12.4", "Dress code",
             "Dress in business casual clothes on working days. Fridays are casual dress days, when jeans and "
             "t-shirts are fine.\n\nDress formally for client meetings, whatever the day."),
            ("12.5", "Social media",
             "Do not share client names, project details or internal documents on social media. Only the "
             "communications team speaks for the company in public.\n\nYou may share the company's public job posts."),
            ("12.6", "Use of company resources",
             "Use company equipment, software and internet mainly for work. Light personal use is allowed if it does "
             "not affect your work or break the law."),
            ("12.7", "Reporting concerns",
             f"Report fraud, bribery or any breach of this code to the ethics helpline or to ethics@{DOMAIN}. Reports "
             f"can be anonymous.\n\nEmployees who report in good faith are protected."),
        ]),
        ("13", "Probation, performance and rewards", "This chapter covers your first months, reviews and rewards.", [
            ("13.1", "Probation",
             f"New employees are on a probation period of {v['probation']} months from the joining date. Your manager may "
             f"extend probation once, by up to {v['prob_ext']} months, with written reasons.\n\nYou are confirmed by "
             f"letter at the end of probation."),
            ("13.2", "Performance reviews",
             f"Performance is reviewed once a year, in {v['appraisal_month']}. Goals are set at the start of the review "
             f"year and checked mid-year.\n\nRatings are on a five-point scale. You can ask for a second review by your "
             f"department head within 15 days of receiving your rating."),
            ("13.3", "Employee referral bonus",
             f"If someone you refer is hired, you receive a referral bonus of {inr(v['referral'])}. The bonus is paid "
             f"after the new employee completes {v['referral_months']} months with the company.\n\nReferrals for "
             f"interns, and for people who applied to us in the last six months, do not earn a bonus."),
            ("13.4", "Long service awards",
             "Employees receive a long service award, a certificate and a gift voucher chosen by HR, after five, ten "
             "and fifteen years of service."),
        ]),
        ("14", "Health and safety", "This chapter covers safety at work.", [
            ("14.1", "Fire safety",
             f"Every office holds {v['fire_drills']} fire drills a year. When the alarm sounds, leave by the nearest "
             f"exit and gather at the assembly point.\n\nNever use the lifts during a fire alarm."),
            ("14.2", "First aid and accidents at work",
             "Each floor has a first aid box and trained first aiders, listed next to the lifts. Report every accident "
             "at work to HR on the same day, even a minor one."),
            ("14.3", "Visitors",
             "Visitors must sign in at reception and wear a visitor badge. You are responsible for your visitors while "
             "they are in the office."),
        ]),
        ("15", "Information security and data protection", "This chapter covers how we protect company and client "
                                                           "data.", [
            ("15.1", "Classifying information",
             "Company information is public, internal or confidential. Client data is always confidential. Ask your "
             "manager if you are not sure.\n\nConfidential information must not be emailed to personal accounts."),
            ("15.2", "Reporting security incidents",
             "Report a suspected security incident, such as a phishing email or a lost access card, to the IT desk at "
             "once. Do not try to investigate it yourself."),
            ("15.3", "Personal data of employees",
             "HR keeps employee records only as long as the law requires. You can ask HR for a copy of your own "
             "records at any time."),
        ]),
        ("16", "Grievances and discipline", "This chapter covers how to raise a problem and what happens when rules "
                                            "are broken.", [
            ("16.1", "Raising a grievance",
             "If you have a problem at work, talk to your manager first. If that does not help, raise a grievance "
             "ticket with HR, which will respond within ten working days."),
            ("16.2", "Disciplinary process",
             "A breach of this handbook may lead to a warning, or in serious cases dismissal. You will always be told "
             "what you are accused of and be given a chance to explain before any decision is made."),
        ]),
        ("17", "Pay and payroll", "This chapter covers how and when you are paid. Questions about your own salary "
                                  "go to the payroll team through a ticket on the HR portal.", [
            ("17.1", "Salary payment",
             "Salary is paid on the last working day of each month into the bank account you gave HR when you joined. "
             "If the last working day is a public holiday, salary is paid on the working day before it.\n\nPayslips are "
             "published on the HR portal by the second working day of the next month. Keep your bank details up to "
             "date on the HR portal; changes made after the 20th of a month apply from the next month."),
            ("17.2", "Salary structure",
             f"Your cost to company (CTC) is made up of fixed pay and, for some roles, variable pay. Basic salary is "
             f"{v['basic_pct']}% of fixed pay. The rest of fixed pay is house rent allowance, special allowance and "
             f"the company's provident fund contribution.\n\nVariable pay, where your offer letter includes it, is paid "
             f"once a year after the performance review in 13.2. It depends on both company results and your rating."),
            ("17.3", "Provident fund and gratuity",
             f"The company contributes {v['pf_pct']}% of your basic salary to the provident fund (PF), and the same "
             f"amount is deducted from your salary as your own contribution.\n\nGratuity is paid as the law requires, "
             f"after five years of continuous service. Leave without pay does not count towards the five years."),
            ("17.4", "Income tax declarations",
             "Submit your investment declarations on the HR portal by 30 April each year, and the proofs by 31 "
             "January.\n\nIf proofs are not submitted on time, tax is deducted at the full rate in February and March. "
             "Form 16 is published on the HR portal by 15 June."),
            ("17.5", "Salary corrections",
             "If your salary is wrong, raise a payroll ticket in the same month. Underpayments are corrected in the "
             "next payroll; overpayments are recovered in the next payroll unless you agree a plan with HR."),
        ]),
        ("18", "Learning and career growth", "We want everyone to keep learning. This chapter explains the support "
                                             "available. For paid certifications, see 7.5.", [
            ("18.1", "Learning hours",
             f"Every employee should complete at least {v['training_hours']} hours of learning in a calendar year. "
             f"Courses on the company learning portal count, as do approved external courses.\n\nLearning hours are "
             f"part of your yearly goals and are discussed in the performance review."),
            ("18.2", "Mandatory training",
             "Within 30 days of joining, and again every year, complete the courses on the code of conduct, "
             "information security, and prevention of sexual harassment.\n\nEmployees who have not completed "
             "mandatory training may lose access to company systems until they do."),
            ("18.3", "Internal job moves",
             f"After {v['ijp_months']} months in your current role, you may apply for open roles inside the company. "
             f"You must tell your manager when you apply, but you do not need their approval.\n\nIf you are selected, "
             f"you move to the new role after a handover of up to 30 days."),
            ("18.4", "Buddies and mentors",
             "Every new joiner gets a buddy for the first three months, to help with everyday questions. After "
             "confirmation, you may ask HR for a mentor from another team, for career advice."),
        ]),
        ("19", "Office and facilities", "This chapter covers the office buildings and how to use them.", [
            ("19.1", "ID and access cards",
             f"Wear your ID card where it can be seen at all times in the office. Report a lost card to the "
             f"facilities desk on the same day.\n\nA replacement card costs {inr(v['card_fee'])}, deducted from your "
             f"salary. There is no charge if the card was stolen and you have a police report."),
            ("19.2", "Desks and meeting rooms",
             "Desks are shared. Book a desk on the facilities app before you come to the office, especially on the "
             "anchor day.\n\nBook meeting rooms through the calendar and release them if your meeting is cancelled. "
             "Rooms not used within 15 minutes of the start time are released automatically."),
            ("19.3", "Building opening hours",
             "Offices are open from 07:00 to 22:00 on working days. Working in the office at weekends needs approval "
             "from your manager and a request to the facilities desk a day before."),
            ("19.4", "Clean desk",
             "Clear your desk at the end of each day and lock confidential papers away. Leave nothing on a shared "
             "desk overnight."),
            ("19.5", "Pantry",
             "Tea, coffee and drinking water are free in the pantry on every floor. Please keep the pantry clean and "
             "label any food you leave in the fridge."),
        ]),
        ("20", "Inclusion and wellbeing", "This chapter covers how we make the workplace fair and healthy for "
                                          "everyone.", [
            ("20.1", "Equal opportunity",
             "We hire, pay and promote people on merit. Decisions are never based on gender, religion, caste, age, "
             "disability, marital status or sexual orientation."),
            ("20.2", "Workplace adjustments",
             "Employees with a disability or a long-term health condition can ask HR for adjustments, such as special "
             "equipment, a changed desk or flexible hours. HR agrees the adjustments with you and your manager."),
            ("20.3", "Wellbeing Fridays",
             "On the last Friday of each month, internal meetings end by 15:00 so that people can finish their week "
             "calmly. This is not leave: you are still working and must be reachable.\n\nWellbeing Fridays do not "
             "change the work-from-home rules in 5.1."),
            ("20.4", "Religious observance",
             "During fasting periods and religious festivals, you may ask your manager to shift your working hours, as "
             "long as you are available in core hours."),
        ]),
        ("21", "Working at client sites", "Some of our work happens at our clients' offices. This chapter covers "
                                          "the extra rules for that.", [
            ("21.1", "Client site deputation",
             f"When you are posted to a client site in another city for more than {v['deputation_days']} days, you "
             f"receive a deputation allowance of {inr(v['deputation'])} per month instead of the daily allowance in "
             f"6.2. The company also arranges your stay.\n\nPostings shorter than {v['deputation_days']} days are "
             f"business travel, and chapter 6 applies."),
            ("21.2", "Client rules and confidentiality",
             "At a client site, follow the client's security and conduct rules as well as this handbook. Never take "
             "client documents or data off the client's systems."),
            ("21.3", "Holidays at a client site",
             "When you work at a client site, you follow the company's holiday list in 10.1. If the client's office is "
             "closed on a working day, you work from home that day."),
        ]),
        ("22", "Joining the company", "This chapter covers your first days with us. HR sends a joining kit by email "
                                      "a week before your joining date.", [
            ("22.1", "Before your first day",
             "Upload these documents on the HR portal before you join: proof of identity, proof of address, your "
             "degree certificates, and the relieving letter from your last employer if you had one.\n\nIf a document "
             "is not ready, tell HR before your joining date. You can join without it, but your confirmation after "
             "probation waits until it is uploaded."),
            ("22.2", "Your first week",
             "Your first three days are the induction programme. You meet HR, IT and the leaders of your department, "
             "collect your laptop and ID card, and complete the mandatory training in 18.2.\n\nYour manager meets you "
             "in the first week to agree your goals for probation."),
            ("22.3", "Background verification",
             "An outside agency checks your education, previous employment and address within 30 days of joining. "
             "The agency may call your previous employers and visit your address.\n\nIf the check finds that "
             "information you gave us was false, the company may end your employment without notice."),
            ("22.4", "Joining bonus",
             f"Some offer letters include a joining bonus. It is paid with your first salary. If you leave the company "
             f"within {v['join_bonus_months']} months of joining, you repay the full joining bonus in your full and "
             f"final settlement.\n\nThe joining bonus is separate from the referral bonus in 13.3."),
        ]),
        ("23", "Your records and letters from HR", "This chapter covers how to keep your records up to date and how to "
                                                   "ask HR for letters.", [
            ("23.1", "Updating your details",
             "Update your address, phone number and emergency contact on the HR portal within seven days of any "
             "change. Changes to your bank account follow the dates in 17.1.\n\nKeep your emergency contact up to "
             "date: HR calls this person if you are hurt at work or while travelling."),
            ("23.2", "Changing your name",
             "To change your name in company records, for example after marriage, upload the gazette notice or the "
             "marriage certificate on the HR portal. Your email address can be changed at the same time if you ask."),
            ("23.3", "Letters from HR",
             f"HR issues employment letters, address proof letters and salary certificates on request through the "
             f"HR portal. Letters are issued within {v['letter_days']} working days and are signed digitally.\n\nHR "
             f"does not issue letters to banks or landlords without your written request."),
            ("23.4", "Visa letters",
             "For a business visa, HR issues an invitation or support letter once your international trip is "
             "approved (see 6.3). For a personal visa, HR issues an employment letter like any other letter in "
             "23.3."),
        ]),
        ("24", "Environment and sustainability", "We want to reduce the company's impact on the environment. "
                                                 "Everyone can help.", [
            ("24.1", "Printing and paper",
             "Print only when you must, and print on both sides. Confidential papers go in the locked shredding "
             "bins, never in the ordinary waste."),
            ("24.2", "Getting to work",
             "Please use public transport, walk, cycle or share a car when you can. The facilities desk keeps a "
             "carpool list for each office. Cycle stands are available at every office."),
            ("24.3", "Old electronics",
             "Old phones, chargers and cables, both company and personal, can be dropped in the e-waste box at "
             "reception. The company sends them to a certified recycler every quarter."),
        ]),
        ("25", "Questions about policies", "This chapter explains how policies are changed and what to do when a "
                                           "policy does not fit your case.", [
            ("25.1", "Exceptions to a policy",
             "Only the head of HR can approve an exception to a policy in this handbook, and only in writing. A "
             "promise made in a meeting or a chat message is not an exception.\n\nIf your case is not covered by "
             "this handbook, raise a ticket with HR. Do not rely on what a colleague tells you."),
            ("25.2", "Suggesting a change",
             "Anyone can suggest a change to a policy through the HR portal. HR reviews all suggestions every "
             "January, when the handbook is updated, and replies to each one."),
            ("25.3", "When this handbook and the law differ",
             "If any part of this handbook gives you less than the law of your state requires, the law applies. HR "
             "will correct the handbook in the next version."),
        ]),
        ("A", "Appendix A: Superseded policies (for reference only)",
         "The policies in this appendix are no longer in force. They are kept only so that older records can be "
         "understood. Do not use them for any decision.", [
            ("A.1", "Work from home policy 2023 (superseded by 5.1)",
             f"Under the 2023 policy, employees could work from home up to {v['old_wfh']} days a week with manager "
             f"approval. There was no anchor day. This policy ended on 31 March 2025."),
            ("A.2", "Earned leave carry forward 2022 (superseded by 4.2)",
             f"Up to 31 December 2024, employees could carry forward up to {v['old_carry']} days of earned leave into "
             f"the next year. Earned leave above that limit was paid out every year."),
            ("A.3", "Mobile phone reimbursement 2021 (superseded by 7.4)",
             f"Employees could claim their actual mobile phone bill up to {inr(v['old_mobile'])} per month, with the "
             f"bill attached. This ended on 31 March 2025."),
            ("A.4", "Notice period 2020 (superseded by 8.1)",
             f"Under the 2020 policy, all confirmed employees served a notice period of {v['old_notice']} days."),
        ]),
        ("B", "Appendix B: Abbreviations", "Short forms used in this handbook.", [
            ("B.1", "Abbreviations",
             "- CL: casual leave (4.1).\n- EL: earned leave (4.2).\n- SL: sick leave (4.3).\n- LWP: leave without pay "
             "(4.8).\n- WFH: work from home (5.1).\n- F&F: full and final settlement (8.3).\n- CTC: cost to company, "
             "the annual fixed salary.\n- IC: Internal Committee (12.3)."),
        ]),
    ]


def examples(v: dict) -> dict[str, str]:
    """Worked examples and how-to steps, added to the end of some sections."""
    half = v["earned"] // 2
    return {
        "2.3": f"Example: Ravi arrives after the grace period on {v['late_count']} days in March. HR deducts half a "
               f"day of casual leave from his balance at the end of March.",
        "2.4": "How to claim a compensatory off:\n\n1. Your manager approves the weekend work on the HR portal before "
               "the day.\n2. After the weekend, mark the day as worked on the HR portal.\n3. Apply for the "
               "compensatory off like any other leave.",
        "3.1": f"Example: an employee who joins on 1 July receives half of the yearly leave for that first year, so "
               f"{half} days of earned leave instead of {v['earned']}.",
        "3.2": "How to apply for leave:\n\n1. Open the HR portal and choose Leave, then Apply.\n2. Pick the kind of "
               "leave and the dates. The portal shows your balance.\n3. Add a short reason and submit. Your manager "
               "gets an email.\n4. Check the status on the portal. You also get an email when it is approved.",
        "4.2": f"Example: Meera ends the year with {v['el_carry'] + 8} unused days of earned leave. Only "
               f"{v['el_carry']} of them move into the new leave year; the other 8 days lapse.",
        "4.3": "How to upload a medical certificate: open the leave request on the HR portal, choose Attach, and "
               "upload a clear photo or PDF of the certificate. HR may ask to see the original.",
        "4.8": f"Example: an employee with no leave balance needs {v['lwp'] + 10} days off for a family matter. "
               f"The first {v['lwp']} days can be approved by the manager and department head; the remaining 10 "
               f"days need the head of HR.",
        "5.1": "Example: if your team works from home on Monday and Tuesday, you work from the office on the other "
               "working days. Swapping days within the same week is allowed with your manager's agreement.",
        "5.3": "The home internet allowance is shown as a separate line on your payslip.",
        "6.1": "How to book travel:\n\n1. Create a travel request on the HR portal with the dates, places and "
               "purpose.\n2. Your manager approves it.\n3. The travel desk emails you the tickets and hotel booking.",
        "6.2": f"Example: a grade G2 employee on a three-night trip to Pune receives {inr(v['da_g2'] * 3)} as daily "
               f"allowance (three nights at {inr(v['da_g2'])}).",
        "7.1": "How to claim:\n\n1. Open the HR portal and choose Expenses, then New claim.\n2. Add each expense with "
               "its date, amount and category.\n3. Attach the receipts.\n4. Submit. Your manager approves, then "
               "finance checks and pays.",
        "7.3": f"Example: a dinner for you and two clients may cost up to {inr(v['meal_limit'] * 3)} in total, as the "
               f"limit is per person.",
        "8.1": "Example: if HR receives your resignation on 10 March, your notice period starts on 11 March.",
        "8.3": "The settlement is paid into the same bank account as your salary. A statement showing every item is "
               "emailed to your personal email address.",
        "9.3": f"Example: if the repair of a laptop damaged through carelessness costs {inr(20000)}, you pay "
               f"{inr(20000 * v['damage_pct'] // 100)}.",
        "10.2": "How to take a floating holiday: apply for it on the HR portal as leave of the kind Floating holiday, "
                "and choose the date from the list.",
        "11.1": "How to make a claim: for a planned hospital stay, tell the insurance desk on the HR portal at least "
                "three days before. For an emergency, the hospital contacts the insurer directly; show your health "
                "card at the hospital.",
        "13.3": "How to refer someone: upload their CV on the referrals page of the HR portal. You can track the "
                "status of each referral on the same page.",
        "21.1": f"Example: a three-month posting at a client site in Chennai earns {inr(v['deputation'] * 3)} as "
                f"deputation allowance.",
    }


def handbook(v: dict) -> str:
    out = [f"# {CO}: Employee Handbook", "",
           "Version 7.2, applies from 1 April 2026. Owner: People team (HR). For internal use only.", "",
           "## Contents", ""]
    chs, extra = chapters(v), examples(v)
    out += [f"- {num}. {title}" if num.isdigit() else f"- {title}" for num, title, _, _ in chs] + [""]
    for num, title, intro, secs in chs:
        out += [f"## {num}. {title}" if num.isdigit() else f"## {title}", "", intro, ""]
        for sid, stitle, body in secs:
            out += [f"### {sid} {stitle}", "", body, ""] + ([extra[sid], ""] if sid in extra else [])
    return "\n".join(out)


def sample_questions(v: dict) -> list[dict]:
    """A few questions with answers from YOUR handbook. `must_include`: what a correct answer has to contain."""
    return [
        {"question": "How many casual leaves do I get in a year?", "section": "4.1",
         "answer": f"{v['casual']} days of casual leave a year.", "must_include": [str(v["casual"])]},
        {"question": "How many days a week can I work from home?", "section": "5.1",
         "answer": f"Up to {v['wfh_days']} days a week, but not on {v['anchor']}.", "must_include": [str(v["wfh_days"])]},
        {"question": "What is the hotel limit per night for grade G2 in India?", "section": "6.2",
         "answer": f"{inr(v['hotel_g2'])} per night.", "must_include": [str(v["hotel_g2"])]},
        {"question": "What is the notice period for a manager?", "section": "8.1",
         "answer": f"{v['notice_mgr']} days.", "must_include": [str(v["notice_mgr"])]},
        {"question": "How much memory do software engineers get in their laptop?", "section": "9.1",
         "answer": f"{v['dev_ram']} GB.", "must_include": [str(v["dev_ram"])]},
        {"question": "What is the sum insured for my parents?", "section": "11.2",
         "answer": f"{inr(v['parent_cover'])} per year, and you pay the premium.",
         "must_include": [str(v["parent_cover"])]},
        {"question": "How long is probation?", "section": "13.1",
         "answer": f"{v['probation']} months.", "must_include": [str(v["probation"])]},
        {"question": "Is there a free bus from the railway station to the office?", "section": None,
         "answer": "The handbook does not cover this. Please ask HR.", "must_include": ["ask hr"]},
    ]


def make(email: str, out: Path = HERE, salt: str = "") -> Path:
    v = values(email, salt)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "handbook.md"
    path.write_text(handbook(v), encoding="utf-8")
    (out / "sample_qa.json").write_text(json.dumps(sample_questions(v), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--me", required=True, help="the email your invitation was sent to")
    args = ap.parse_args()
    path = make(args.me)
    print(f"made {path.name} ({len(path.read_text(encoding='utf-8').split())} words) and sample_qa.json "
          f"for {args.me.strip().lower()}")
