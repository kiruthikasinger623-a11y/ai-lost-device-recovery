const CACHE_NAME = "device-recovery-v1";

const APP_FILES = [
    "/",
    "/static/style.css",
    "/static/manifest.json"
];


self.addEventListener(
    "install",
    function (event) {

        event.waitUntil(
            caches.open(CACHE_NAME)
                .then(
                    function (cache) {

                        return cache.addAll(
                            APP_FILES
                        );

                    }
                )
        );

        self.skipWaiting();

    }
);


self.addEventListener(
    "activate",
    function (event) {

        event.waitUntil(
            self.clients.claim()
        );

    }
);


self.addEventListener(
    "fetch",
    function (event) {

        event.respondWith(

            fetch(event.request)
                .catch(
                    function () {

                        return caches.match(
                            event.request
                        );

                    }
                )

        );

    }
);