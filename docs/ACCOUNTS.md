# Accounts

- Every page of the application except the welcome, sign-in and sign-up pages needs an account.
- **There is no default account.** Create one on `/signup`. Passwords are stored as salted scrypt hashes in Redis; sessions are random
  cookie tokens with an expiry (7 days; a Google session at most 1 hour).
- On a private test server you can create one account at start-up by setting **both** `AAC_DEMO_USERNAME` and `AAC_DEMO_PASSWORD`.
  Do not do this on a server that other people can reach.
- Google sign-in is optional: put the web configuration of your own Firebase project into `indic-generative-aac/frontend/accounts.js`
  and `index.html` (the files contain placeholders) and set `AAC_FIREBASE_PROJECT_ID`.
- Personal voices, bookmarks, history and frequent words are kept per account on the machine that runs the server. The only requests to other hosts are the Firebase scripts loaded from Google's CDN (for the optional Google sign-in) and, if you add a key, the optional picture provider.
- More than 20 sign-up or sign-in attempts from one address within 10 minutes are answered with HTTP 429.
