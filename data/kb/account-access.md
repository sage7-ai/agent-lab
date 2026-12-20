# Account access and sign-in

## Password reset
Customers reset their own password from the sign-in page with "Forgot password". The reset link expires after 60 minutes.
Support never asks for a password and never sets one on the customer's behalf.

## Locked out of two-factor authentication
If a customer has lost their two-factor device and has no recovery codes, support cannot remove two-factor authentication.
Escalate to account_mgmt, who verify identity before any change. Priority P2 if the customer is fully blocked.

## Single sign-on (SSO) errors
Team workspaces using SSO see error E-SSO-401 when their identity provider certificate has expired.
The workspace admin must upload the new certificate under Settings > Security. Priority P2.
