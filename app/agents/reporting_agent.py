
import csv
import json
import html
from pathlib import Path
from datetime import datetime, timezone


class ReportingAgent:

    PRIORITY_MAP = {
        "running_detected": "HIGH",
        "rapid_movement_detected": "HIGH",
        "sudden_acceleration": "MEDIUM",
        "sudden_direction_change": "MEDIUM",
        "behavior_changed": "LOW",
        "animal_appeared": "INFO",
        "animal_disappeared": "INFO",
        "video_ended_while_visible": "INFO",
    }

    def __init__(self, output_dir="data/outputs/reports"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def load_json(path):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Input report not found: {path}")

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def get_event_type(event):
        return str(
            event.get("event_type")
            or event.get("type")
            or event.get("event")
            or "unknown"
        )

    @staticmethod
    def get_timestamp(event):
        return (
            event.get("timestamp")
            or event.get("timestamp_seconds")
            or event.get("time")
            or event.get("datetime")
            or "Unknown"
        )

    def classify_alert(self, event):
        event_type = self.get_event_type(event)

        return {
            "priority": self.PRIORITY_MAP.get(event_type, "INFO"),
            "event_type": event_type,
            "animal_id": event.get("animal_id")
            or event.get("track_id")
            or "Unknown",
            "species": event.get("species", "Unknown"),
            "timestamp": self.get_timestamp(event),
            "description": (
                event.get("description")
                or event.get("details")
                or event.get("message")
                or event_type.replace("_", " ").title()
            ),
            "source_event": event
        }

    def build_summary(self, data, alerts):
        tracks = data.get("tracks", [])
        events = data.get("events", [])

        species_counts = data.get("species_counts", {})
        event_counts = data.get("event_counts", {})

        if not species_counts:
            for track in tracks:
                species = track.get("species", "unknown")
                species_counts[species] = (
                    species_counts.get(species, 0) + 1
                )

        if not event_counts:
            for event in events:
                event_type = self.get_event_type(event)
                event_counts[event_type] = (
                    event_counts.get(event_type, 0) + 1
                )

        return {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "source_video": data.get(
            "video_path",
            data.get(
                "source_video",
                data.get("video", "Unknown")
                )
            ),

            "total_tracks": len(tracks),
            "total_events": len(events),
            "total_alerts": len(alerts),

            "priority_counts": {
                priority: sum(
                    1 for alert in alerts
                    if alert["priority"] == priority
                )
                for priority in ["HIGH", "MEDIUM", "LOW", "INFO"]
            },

            "species_counts": species_counts,
            "event_counts": event_counts,

            "alerts": alerts
        }

    def save_json(self, data, path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, default=str)

    def save_csv(self, alerts, path):
        fields = [
            "priority",
            "event_type",
            "animal_id",
            "species",
            "timestamp",
            "description"
        ]

        with open(
            path, "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()

            for alert in alerts:
                writer.writerow({
                    key: alert.get(key, "")
                    for key in fields
                })

    def save_html(self, summary, path):
        rows = []

        for alert in summary["alerts"]:
            rows.append(f"""
                <tr>
                    <td>{html.escape(str(alert['priority']))}</td>
                    <td>{html.escape(str(alert['event_type']))}</td>
                    <td>{html.escape(str(alert['animal_id']))}</td>
                    <td>{html.escape(str(alert['species']))}</td>
                    <td>{html.escape(str(alert['timestamp']))}</td>
                    <td>{html.escape(str(alert['description']))}</td>
                </tr>
            """)

        species_rows = "".join(
            f"<tr><td>{html.escape(str(name))}</td>"
            f"<td>{count}</td></tr>"
            for name, count in summary["species_counts"].items()
        )

        event_rows = "".join(
            f"<tr><td>{html.escape(str(name))}</td>"
            f"<td>{count}</td></tr>"
            for name, count in summary["event_counts"].items()
        )

        document = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>Wildlife Intelligence Report</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    margin: 35px;
                    background: #f4f6f8;
                    color: #222;
                }}
                h1, h2 {{ color: #173b32; }}
                .cards {{
                    display: flex;
                    flex-wrap: wrap;
                    gap: 15px;
                }}
                .card {{
                    background: white;
                    padding: 20px;
                    border-radius: 8px;
                    min-width: 150px;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    background: white;
                    margin-bottom: 25px;
                }}
                th, td {{
                    border: 1px solid #ddd;
                    padding: 10px;
                    text-align: left;
                }}
                th {{ background: #173b32; color: white; }}
            </style>
        </head>
        <body>
            <h1>Wildlife Intelligence Report</h1>
            <p>Generated: {html.escape(summary['generated_at'])}</p>
            <p>Source: {html.escape(str(summary['source_video']))}</p>

            <div class="cards">
                <div class="card">
                    <h2>{summary['total_tracks']}</h2>
                    <p>Total Tracks</p>
                </div>
                <div class="card">
                    <h2>{summary['total_events']}</h2>
                    <p>Total Events</p>
                </div>
                <div class="card">
                    <h2>{summary['total_alerts']}</h2>
                    <p>Total Alerts</p>
                </div>
            </div>

            <h2>Species Summary</h2>
            <table>
                <tr><th>Species</th><th>Count</th></tr>
                {species_rows}
            </table>

            <h2>Event Summary</h2>
            <table>
                <tr><th>Event</th><th>Count</th></tr>
                {event_rows}
            </table>

            <h2>Detected Alerts</h2>
            <table>
                <tr>
                    <th>Priority</th>
                    <th>Event</th>
                    <th>Animal ID</th>
                    <th>Species</th>
                    <th>Timestamp</th>
                    <th>Description</th>
                </tr>
                {''.join(rows)}
            </table>
        </body>
        </html>
        """

        path.write_text(document, encoding="utf-8")

    def run(self, input_path):
        data = self.load_json(input_path)

        events = data.get("events", [])

        alerts = [
            self.classify_alert(event)
            for event in events
        ]

        summary = self.build_summary(data, alerts)

        stem = Path(input_path).stem.replace(
            "_events", ""
        )

        json_path = self.output_dir / f"{stem}_report.json"
        csv_path = self.output_dir / f"{stem}_alerts.csv"
        html_path = self.output_dir / f"{stem}_report.html"

        self.save_json(summary, json_path)
        self.save_csv(alerts, csv_path)
        self.save_html(summary, html_path)

        print("\n========== WILDLIFE REPORT ==========")
        print(f"Total tracks : {summary['total_tracks']}")
        print(f"Total events : {summary['total_events']}")
        print(f"Total alerts : {summary['total_alerts']}")

        print("\nAlert priorities:")
        for priority, count in summary["priority_counts"].items():
            print(f"{priority}: {count}")

        print("\nGenerated files:")
        print(json_path)
        print(csv_path)
        print(html_path)

        return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Wildlife Reporting and Alert Agent"
    )

    parser.add_argument(
        "input",
        help="Path to Phase 6 event JSON report"
    )

    args = parser.parse_args()

    agent = ReportingAgent()
    agent.run(args.input)
