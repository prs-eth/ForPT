// Teaser video: play with controls when the cover is clicked; show the cover again at the end.
document.addEventListener('DOMContentLoaded', function () {
    const wrapper = document.getElementById('teaserVideo');
    if (!wrapper) return;
    const video = wrapper.querySelector('video');
    const cover = wrapper.querySelector('.teaser-video-cover');

    cover.addEventListener('click', function () {
        wrapper.classList.add('is-playing');
        video.controls = true;
        video.play();
    });

    video.addEventListener('ended', function () {
        wrapper.classList.remove('is-playing');
        video.controls = false;
        video.currentTime = 0;
    });
});
