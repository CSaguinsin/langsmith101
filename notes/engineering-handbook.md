# Engineering handbook

## Stack
- Bike firmware: Rust
- Mobile app: React Native
- Backend: Python (FastAPI) on AWS, with PostgreSQL

## Deploys
- Production deploys happen on Tuesdays and Thursdays.
- No deploys on Fridays or on the day before a company holiday.
- Firmware updates roll out to 5% of bikes first, then to everyone after 48 hours with no new crash reports.

## On-call
- One engineer is on call per week. Handoff is Monday at 10am Pacific.
- Sev 1 (bikes unsafe or unrideable): respond within 15 minutes.
- Sev 2 (app or checkout down): respond within 1 hour.
