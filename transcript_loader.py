from youtube_transcript_api import YouTubeTranscriptApi
from urllib.parse import urlparse, parse_qs

def get_video_transcript(url):
    """
    Extracts the video ID from a YouTube URL and fetches the transcript.
    """
    try:
        # Extract video ID from URL
        parsed_url = urlparse(url)
        if parsed_url.hostname == 'youtu.be':
            video_id = parsed_url.path[1:]
        else:
            video_id = parse_qs(parsed_url.query)['v'][0]

        # Fetch transcript using new API
        ytt_api = YouTubeTranscriptApi()
        fetched_transcript = ytt_api.fetch(video_id)
        
        # Convert to raw data and combine text parts into one string
        transcript_list = fetched_transcript.to_raw_data()
        full_text = " ".join([entry['text'] for entry in transcript_list])
        return full_text
    
    except Exception as e:
        raise Exception(f"Could not retrieve transcript. Reason: {e}")